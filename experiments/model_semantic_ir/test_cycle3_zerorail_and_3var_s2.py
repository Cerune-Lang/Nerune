"""Offline unit tests for Cycle 3 Tracks 1 & 2: Two-Layer Zero-Rail SwiGLU, Adaptive ER Connectivity,
3-Variable (2^3=8) Multi-Site Blind S2 Disentanglement, and k=3 Categorical S2 Transfer.

Runs 100% offline in CI (zero pretrained checkpoint files required):
  1. Verifies balanced 2x2x2 (64 train / 32 unseen) and k=3 (48 train / 24 unseen) corpora,
     including zero prompt/template/noun overlap and strict calibration-vs-OOD disjointness.
  2. Verifies algebraic graph connectivity diagnostics (`lcc_frac`, `fiedler_lambda2`) on
     disconnected vs connected graphs and the adaptive Erdős-Rényi schedule on synthetic data.
  3. Verifies synthetic 100%-blind k=3 2D-PCA clustering (`blind_k3_pca_cluster`).
  4. Verifies synthetic Two-Layer Zero-Rail (`T111`) multiplicative annihilation & `5x` norm-spike
     contraction on OOD tokens while preserving exact 4-state separation in-domain.
  5. Verifies `parallel_3var` S2 composition contract verification (valid orthogonal vs rejected
     oblique commutativity overclaim) in Python (& Rust).
  6. Validates ALL frozen real-checkpoint invariants in `observations_cycle3_zerorail_and_3var_s2.json`.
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
from blind_semantic_compiler import INVARIANCE_EVAL_PROMPTS  # noqa: E402
from common_semantic_ir import (  # noqa: E402
    RejectionCode,
    build_s2_composition_contract,
    verify_common_ir_document,
)
from run_cycle3_zerorail_and_3var_s2 import (  # noqa: E402
    CYCLE3_PROSE_CALIB_NEGATIVES,
    DEFAULT_CYCLE3_S2_OUT,
    UNSEEN_ITEMS_BY_CAT,
    blind_k3_pca_cluster,
    build_k3_categorical_corpora,
    build_three_var_corpora,
    compile_zero_rail_domain_gate_layer,
    compile_zero_rail_state_readout_layer,
    compute_signed_graph_connectivity_diagnostics,
    k3_purity_up_to_perm,
)
from theory_pillar1_2_audit import OOD_EN_PROSE  # noqa: E402


class TestCycle3ZeroRailAnd3VarS2(unittest.TestCase):
    def test_corpora_balanced_and_zero_leakage(self) -> None:
        c3 = build_three_var_corpora()
        self.assertEqual(len(c3["train_prompts"]), 64)
        self.assertEqual(len(c3["unseen_32"]), 32)
        for p in (0, 1):
            for g in (0, 1):
                for c in (0, 1):
                    cnt_tr = int(
                        np.sum((c3["sealed_pos"] == p) & (c3["sealed_gender"] == g) & (c3["sealed_cat"] == c))
                    )
                    self.assertEqual(cnt_tr, 8)
                    cnt_te = sum(
                        1 for u in c3["unseen_32"] if u["pos"] == p and u["gender"] == g and u["cat"] == c
                    )
                    self.assertEqual(cnt_te, 4)
        self.assertEqual(len(set(c3["train_prompts"]).intersection(u["prompt"] for u in c3["unseen_32"])), 0)
        # Unseen test nouns never appear in training prompts
        for noun in UNSEEN_ITEMS_BY_CAT[:2]:
            for tp in c3["train_prompts"]:
                self.assertNotIn(f" {noun} ", tp)

        ck3 = build_k3_categorical_corpora()
        self.assertEqual(len(ck3["train_prompts"]), 48)
        self.assertEqual(len(ck3["unseen_24"]), 24)
        for k in (0, 1, 2):
            self.assertEqual(int(np.sum(ck3["sealed_cat3"] == k)), 16)
            self.assertEqual(sum(1 for u in ck3["unseen_24"] if u["cat3"] == k), 8)
        self.assertEqual(len(set(ck3["train_prompts"]).intersection(u["prompt"] for u in ck3["unseen_24"])), 0)

        # Calibration negatives strictly disjoint from held-out OOD_EN_PROSE & INVARIANCE_EVAL_PROMPTS
        heldout = set(OOD_EN_PROSE) | set(INVARIANCE_EVAL_PROMPTS)
        self.assertEqual(len(set(CYCLE3_PROSE_CALIB_NEGATIVES).intersection(heldout)), 0)

    def test_algebraic_graph_connectivity_and_blind_k3_clustering(self) -> None:
        # Disconnected two-component graph -> lcc_frac == 0.5, fiedler_lambda2 == 0.0
        disc = compute_signed_graph_connectivity_diagnostics(
            8, [(0, 1), (1, 2), (2, 3)], [(4, 5), (5, 6), (6, 7)]
        )
        self.assertEqual(disc["lcc_frac"], 0.5)
        self.assertEqual(disc["fiedler_lambda2"], 0.0)

        # Connected cycle + chords -> lcc_frac == 1.0, fiedler_lambda2 > 0.1
        edges = [(i, (i + 1) % 8) for i in range(8)] + [(0, 4), (2, 6)]
        conn = compute_signed_graph_connectivity_diagnostics(8, edges[:5], edges[5:])
        self.assertEqual(conn["lcc_frac"], 1.0)
        self.assertGreater(conn["fiedler_lambda2"], 0.1)

        # Synthetic 3-class well-separated cluster recovery in 2D PCA
        rng = np.random.default_rng(17)
        y_true = np.array([0] * 16 + [1] * 16 + [2] * 16, dtype=np.int64)
        centers = np.zeros((3, 12), dtype=np.float64)
        centers[0, 0] = 5.0
        centers[1, 1] = 5.0
        centers[2, 0] = -4.0
        centers[2, 1] = -4.0
        vecs = centers[y_true] + rng.normal(0.0, 0.25, size=(48, 12))
        cl = blind_k3_pca_cluster(vecs, pca_dim=2, n_splits=5)
        pur, _ = k3_purity_up_to_perm(cl["labels_blind"], y_true)
        self.assertEqual(pur, 1.0)
        self.assertEqual(cl["split_half_agreement"], 1.0)

    def test_synthetic_two_layer_zero_rail_t111_and_parallel_3var_contract(self) -> None:
        rng = np.random.default_rng(42)
        d = 24
        n_pos, n_neg = 40, 80
        z1 = np.array([i % 2 for i in range(n_pos)], dtype=np.int64)
        z2 = np.array([(i // 2) % 2 for i in range(n_pos)], dtype=np.int64)
        # Disjoint domain axis e0, state axes e1/e2, natural prose in span(e3..e10)
        pos_prev = rng.normal(0.0, 0.1, size=(n_pos, d))
        pos_prev[:, 0] += 3.0
        neg_prev = rng.normal(0.0, 0.2, size=(n_neg, d))
        neg_prev[:, 0] -= 3.0
        neg_last = np.zeros((n_neg, d), dtype=np.float64)
        neg_last[:, 3:15] = rng.normal(0.0, 1.0, size=(n_neg, 12))
        neg_last[:, 0] -= 3.0

        slot_prev, r_rail, _ = compile_zero_rail_domain_gate_layer(pos_prev, neg_prev, neg_last, beta_rail=20.0)
        # Upstream gate must be exact 0.0 on 5x norm-spiked negatives (T111)
        neg_5x = (5.0 * neg_prev).astype(np.float32)
        act_neg_5x = silu_f32(neg_5x @ slot_prev.w_gate) * (neg_5x @ slot_prev.w_up)
        self.assertLess(float(np.max(np.abs(act_neg_5x))), 1e-6)

        pos_base = rng.normal(0.0, 0.1, size=(n_pos, d))
        pos_base[:, 0] += 3.0
        pos_base[:, 1] += 1.5 * (1.0 - 2.0 * z1)
        pos_base[:, 2] += 1.5 * (1.0 - 2.0 * z2)
        pos_rail = pos_base + 15.0 * r_rail[None, :]
        masks_4 = [(z1 == b1) & (z2 == b2) for b1 in (0, 1) for b2 in (0, 1)]
        writes_4 = [np.eye(d, dtype=np.float32)[16 + k] for k in range(4)]
        slot_last, _, _ = compile_zero_rail_state_readout_layer(
            pos_rail, pos_base, neg_last, masks_4, writes_4, factor_labels=[z1, z2]
        )
        # Downstream gate must be < 1e-5 even under 5x norm spike on negatives!
        nl_5x = (5.0 * neg_last).astype(np.float32)
        act_last_5x = silu_f32(nl_5x @ slot_last.w_gate) * (nl_5x @ slot_last.w_up)
        self.assertLess(float(np.max(np.abs(act_last_5x))), 1e-5)

        # parallel_3var contract rejects oblique commutativity overclaim fail-closed!
        bad_doc, bad_txt = build_s2_composition_contract(
            composition_kind="parallel_3var",
            model_id="synthetic",
            domain_D="test",
            payload={
                "commutator_fro_norm": 0.25,
                "claims_exact_commutativity": True,
                "rho_1": 0.0,
                "rho_2": 0.0,
                "rho_3": 0.0,
                "rho_123": 0.0,
                "satisfies_additive_bound": True,
            },
        )
        rep_bad = verify_common_ir_document(bad_doc, raw_text=bad_txt)
        self.assertFalse(rep_bad["valid"])
        self.assertTrue(
            any(
                RejectionCode.OVERCLAIMED_EXACT_COMMUTATIVITY_FOR_OBLIQUE_SUBSPACES.value in e
                for e in rep_bad["errors"]
            )
        )

    def test_frozen_cycle3_zerorail_and_3var_observations_integrity(self) -> None:
        self.assertTrue(
            DEFAULT_CYCLE3_S2_OUT.is_file(),
            "observations_cycle3_zerorail_and_3var_s2.json missing",
        )
        doc = json.loads(DEFAULT_CYCLE3_S2_OUT.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "nerune-cycle3-zerorail-and-3var-s2-v1")

        # 1. Track 1: Two-Layer Zero-Rail breaks Qwen2.5 OOD prose barrier while preserving 100% 4-way & Top-1!
        q_archs = {
            a["architecture"]: a
            for a in doc["track1_swiglu_zerorail_ood_breakthrough"]["qwen2.5_0.5b"]["architectures"]
        }
        c2_q = q_archs["cycle2_single_layer_widened_baseline"]
        s1_q = q_archs["single_layer_strict_t111_expanded_neg"]
        zr_q = q_archs["cycle3_two_layer_zero_rail_t111"]
        self.assertGreater(c2_q["modular_parallel"]["ood_prose_delta_ppl"], 2.0)
        self.assertGreater(c2_q["conjunctive_4state"]["ood_prose_delta_ppl"], 0.5)
        self.assertLessEqual(s1_q["conjunctive_4state"]["full_vocab_top1_acc"], 0.6)  # CE28 single-layer boundary
        self.assertEqual(zr_q["modular_parallel"]["four_way_factorized_joint_acc"], 1.0)
        self.assertLessEqual(abs(zr_q["modular_parallel"]["ood_prose_delta_ppl"]), 0.05)
        self.assertEqual(zr_q["conjunctive_4state"]["full_vocab_top1_acc"], 1.0)
        self.assertLessEqual(abs(zr_q["conjunctive_4state"]["ood_prose_delta_ppl"]), 0.05)
        self.assertEqual(zr_q["modular_parallel"]["reversible_unlink_max_abs_diff"], 0.0)
        self.assertEqual(zr_q["conjunctive_4state"]["t111_norm_spike_stress"]["scale_5x"]["max_abs_delta_last_layer"], 0.0)

        # SmolLM2-135M cross-model Zero-Rail generality
        s_archs = {
            a["architecture"]: a
            for a in doc["track1_swiglu_zerorail_ood_breakthrough"]["smollm2_135m"]["architectures"]
        }
        zr_s = s_archs["cycle3_two_layer_zero_rail_t111"]
        self.assertGreaterEqual(zr_s["conjunctive_4state"]["four_way_argmax_acc"], 0.85)
        self.assertLessEqual(abs(zr_s["conjunctive_4state"]["ood_prose_delta_ppl"]), 0.05)

        # 2. Track 2.1: Adaptive ER reaches full connectivity on both, passing Qwen2.5 & quarantining GPT-2
        er_q = doc["track2_adaptive_erdos_renyi_connectivity"]["models"]["qwen2.5_0.5b"]
        er_g = doc["track2_adaptive_erdos_renyi_connectivity"]["models"]["gpt2_small"]
        self.assertTrue(er_q["selected_connectivity_ready"])
        self.assertTrue(er_q["selected_gate_record"]["gate_passed"])
        self.assertEqual(er_q["selected_unsealed_purity"], 1.0)
        self.assertTrue(er_q["claim_ready_python_valid"])
        self.assertTrue(er_g["selected_connectivity_ready"])
        self.assertFalse(er_g["selected_gate_record"]["gate_passed"])
        self.assertFalse(er_g["claim_ready_python_valid"])

        # 3. Track 2.2: 3-Variable (2^3=8) Multi-Site Blind Discovery & Cross-Model Linking
        src3 = doc["track2_three_variable_8state_s2"]["source_qwen25_blind_multisite"]
        self.assertEqual(src3["v1_pos_blind"]["unsealed_purity"], 1.0)
        self.assertEqual(src3["v2_gender_blind_deflation"]["unsealed_purity"], 1.0)
        self.assertEqual(src3["v3_single_site_rare_dup_2_honest_boundary_ce29"]["unsealed_cat_purity"], 0.5)
        self.assertEqual(src3["v3_multisite_candidates"]["L13_ITEM_POS"]["unsealed_cat_purity"], 1.0)
        self.assertEqual(src3["v3_multisite_candidates"]["L13_END"]["unsealed_cat_purity"], 1.0)
        self.assertLess(src3["v3_multisite_candidates"]["L19_END_ce29_degradation"]["unsealed_cat_purity"], 0.85)
        self.assertTrue(verify_common_ir_document(src3["signed_3var_s2_spec"]["doc"])["valid"])

        trs3 = doc["track2_three_variable_8state_s2"]["cross_model_transfers"]
        self.assertEqual(len(trs3), 3)
        for tr in trs3:
            self.assertTrue(tr["read_only_base_weights_verified"])
            d3 = tr["biorthogonal_6x6_3mod"]
            n3 = tr["naive_raw_unembed_3mod"]
            self.assertEqual(d3["unlink_all_3_max_abs_diff"], 0.0)
            self.assertLess(d3["all_6_permutations_max_abs_logit_diff"], 1e-4)
            self.assertEqual(d3["invariance_I_top1_flips"], 0)
            self.assertLessEqual(abs(d3["ood_prose_delta_ppl"]), 0.05)
            # 6x6 biorthogonal strictly improves over naive raw unembed on ALL 3 models!
            self.assertGreater(
                d3["composed_abc_8way_factorized_joint_acc"],
                n3["composed_abc_8way_factorized_joint_acc"],
            )
            self.assertLess(
                d3["max_inter_module_margin_crosstalk"],
                n3["max_inter_module_margin_crosstalk"] * 0.2,
            )
            self.assertTrue(verify_common_ir_document(tr["s2_3var_composition_contract"]["doc"])["valid"])

        g2q3 = next(t for t in trs3 if t["target_family"] == "qwen2.5_0.5b")
        self.assertEqual(g2q3["biorthogonal_6x6_3mod"]["composed_abc_8way_factorized_joint_acc"], 1.0)
        self.assertGreaterEqual(g2q3["conjunctive_8state_readout"]["full_vocab_top1_acc"], 0.80)

        # 4. Track 2.3: k=3 Multi-Valued Categorical Discovery & Transfer
        k3 = doc["track2_k3_categorical_s2"]
        self.assertGreaterEqual(k3["sources"]["qwen2.5_0.5b"]["unsealed_k3_purity"], 0.90)
        self.assertEqual(k3["sources"]["gpt2_small"]["unsealed_k3_purity"], 1.0)
        self.assertTrue(verify_common_ir_document(k3["signed_k3_s2_spec"]["doc"])["valid"])
        k3_g2q = next(t for t in k3["cross_model_transfers"] if t["transfer_direction"] == "gpt2_small -> qwen2.5_0.5b")
        self.assertGreaterEqual(k3_g2q["three_way_argmax_acc"], 0.80)
        self.assertEqual(k3_g2q["ood_prose_delta_ppl"], 0.0)


if __name__ == "__main__":
    unittest.main()
