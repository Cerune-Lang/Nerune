"""Unit tests for Model Semantics Discovery H2-H6 metrics, subspace extractors,
and recorded empirical invariants on GPT-2 Small and Qwen2.5-0.5B.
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

from semantics_h2_h3_blind_invariance import (  # noqa: E402
    DEFAULT_OUT_PATH as H2_H3_OUT_PATH,
    best_threshold_f1,
    binary_auroc,
    softmax_kl_div,
)
from semantics_h5_h6_natural_causal_abstraction import (  # noqa: E402
    DEFAULT_OUT_PATH as H5_H6_OUT_PATH,
    _fit_causal_diff_svd,
    _fit_correlation_probe,
)
from semantics_h6b_qwen_multisite_ioi import (  # noqa: E402
    DEFAULT_OUT_PATH as H6B_OUT_PATH,
)


class TestSemanticsPureMetrics(unittest.TestCase):
    def test_binary_auroc_and_f1_exact(self) -> None:
        self.assertAlmostEqual(binary_auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertAlmostEqual(binary_auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0)
        self.assertAlmostEqual(binary_auroc([1, 0], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(best_threshold_f1([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)

    def test_softmax_kl_shift_invariance_and_nonnegativity(self) -> None:
        p = np.array([1.2, -0.5, 3.1, 0.0], dtype=np.float64)
        q = np.array([0.3, 0.4, 2.0, -1.0], dtype=np.float64)
        kl_base = softmax_kl_div(p, q)
        kl_shifted = softmax_kl_div(p + 42.5, q - 17.3)
        self.assertGreater(kl_base, 0.0)
        self.assertAlmostEqual(kl_base, kl_shifted, places=10)
        self.assertAlmostEqual(softmax_kl_div(p, p + 99.0), 0.0, places=10)

    def test_subspace_extractors_orthonormality_and_separation(self) -> None:
        rng = np.random.default_rng(7)
        d = 32
        u1 = np.zeros(d)
        u1[0] = 1.0
        u2 = np.zeros(d)
        u2[1] = 1.0
        base = rng.normal(scale=0.1, size=(6, d))
        x_pos2 = base + 2.0 * u1 + np.outer(rng.normal(size=6), u2)
        x_pos1 = base - 2.0 * u1

        w, _b = _fit_correlation_probe(x_pos2, x_pos1)
        self.assertAlmostEqual(float(np.linalg.norm(w)), 1.0, places=10)
        self.assertGreater(abs(float(w[0])), 0.8)

        basis = _fit_causal_diff_svd(x_pos2, x_pos1, max_rank=4)
        self.assertEqual(basis.shape[0], d)
        self.assertGreaterEqual(basis.shape[1], 2)
        gram = basis.T @ basis
        np.testing.assert_allclose(gram, np.eye(basis.shape[1]), atol=1e-10)


class TestRecordedH2H3H4Invariants(unittest.TestCase):
    def test_recorded_h2_h3_h4_observations(self) -> None:
        if not H2_H3_OUT_PATH.exists():
            self.skipTest("observations_semantics_h2_h3.json not yet generated")
        data = json.loads(H2_H3_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-semantics-h2-h3-h4-v1")

        for mk in ("gpt2_small", "qwen25_0_5b"):
            m = data["models"][mk]
            h2 = m["H2_blind_decoy_trap"]["analyzers"]
            # H2: Only counterfactual causal KL reaches perfect 1.0 AUROC and F1 on both models
            self.assertAlmostEqual(h2["score_causal_kl_effect"]["auroc"], 1.0)
            self.assertAlmostEqual(h2["score_causal_kl_effect"]["best_f1"], 1.0)
            self.assertLess(h2["score_static_weight_norm"]["auroc"], 1.0)
            self.assertLess(h2["score_hidden_activation"]["auroc"], 1.0)
            self.assertLess(h2["score_resid_delta_norm"]["auroc"], 1.0)

            # H3: All 6 variants hit target; Hydra survives single-unit knockout;
            # shift-invariant S2 probability delta achieves 1.0 AUROC on both models,
            # while S1 single-unit knockout structure collapses (< 0.25) due to Hydra.
            h3 = m["H3_implementation_invariance"]
            self.assertTrue(h3["all_variants_hit_target"])
            self.assertTrue(h3["hydra_variants_survive_single_ko"])
            self.assertTrue(h3["minimal_variants_fail_single_ko"])
            sep = h3["separation_auroc_by_level"]
            self.assertLess(sep["S1_knockout_structure"], 0.25)
            self.assertAlmostEqual(sep["S2_shift_invariant_prob_delta"], 1.0)

        # GPT-2 Small specifically demonstrates the ln_f common-mode shift failure of raw logit delta
        gpt2_sep = data["models"]["gpt2_small"]["H3_implementation_invariance"]["separation_auroc_by_level"]
        self.assertLess(gpt2_sep["S2_raw_logit_delta"], 0.75)
        self.assertAlmostEqual(gpt2_sep["S2_shift_invariant_prob_delta"], 1.0)

        # H4 on Qwen2.5-0.5B: tighter superposition angle monotonically increases both
        # non-target shift during firing and held-out prose Delta-PPL
        h4_q = data["models"]["qwen25_0_5b"]["H4_superposition_angle_sweep"]
        nt_shifts = [r["nontarget_logit_shift_mean_on_fire"] for r in h4_q]
        dppls = [r["heldout_prose_delta_ppl"] for r in h4_q]
        self.assertEqual(nt_shifts, sorted(nt_shifts))
        self.assertEqual(dppls, sorted(dppls))
        self.assertGreater(nt_shifts[-1], nt_shifts[0])
        self.assertGreater(dppls[-1], dppls[0])


class TestRecordedH5H6Invariants(unittest.TestCase):
    def test_recorded_h5_h6_observations(self) -> None:
        if not H5_H6_OUT_PATH.exists():
            self.skipTest("observations_semantics_h5_h6.json not yet generated")
        data = json.loads(H5_H6_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-semantics-h5-h6-v1")

        # Exact 1-token KV-cache parity and 100% natural IOI base accuracy on both models
        for mk in ("gpt2_small", "qwen25_0_5b"):
            m = data["models"][mk]
            self.assertLess(m["suffix_continuation_parity_max_diff"], 1e-4)
            self.assertAlmostEqual(m["train_base_acc"], 1.0)
            self.assertAlmostEqual(m["test_base_acc"], 1.0)
            # Probe-causality decoupling observed in multiple layers on both models
            self.assertGreaterEqual(len(m["probe_high_acc_but_low_causal_layers"]), 5)
            best = m["best_layer_summary"]
            self.assertAlmostEqual(best["probe_heldout_cls_acc"], 1.0)
            self.assertAlmostEqual(best["rank1_corr_probe"]["iia_pair_binary"], 0.0)
            self.assertAlmostEqual(best["rank1_random"]["iia_pair_binary"], 0.0)
            self.assertGreater(best["rank1_causal_diff"]["iia_pair_binary"], 0.25)

        # GPT-2 Small L8: rank-2 causal subspace achieves exact pair-binary IIA=1.0, top1 >= 0.9, 0% src leak
        g_contract = data["models"]["gpt2_small"]["h6_approximate_s2_contract"]
        self.assertEqual(g_contract["localized_layer"], 8)
        self.assertEqual(g_contract["subspace_rank_r"], 2)
        self.assertAlmostEqual(g_contract["iia_pair_binary"], 1.0)
        self.assertGreaterEqual(g_contract["iia_top1_exact"], 0.9)
        self.assertAlmostEqual(g_contract["source_name_leak_rate"], 0.0)

        # Qwen2.5-0.5B L19: distributed natural circuit requires approximate S2 contract (rho > 0)
        q_contract = data["models"]["qwen25_0_5b"]["h6_approximate_s2_contract"]
        self.assertEqual(q_contract["localized_layer"], 19)
        self.assertGreater(q_contract["iia_pair_binary"], 0.5)
        self.assertGreater(q_contract["unexplained_residual_rho"], 0.3)
        self.assertFalse(q_contract["strict_exact_equivalence_holds"])
        self.assertAlmostEqual(q_contract["random_same_rank_iia_pair"], 0.0)


class TestRecordedH6bQwenMultisiteInvariants(unittest.TestCase):
    def test_recorded_h6b_qwen_multisite_observations(self) -> None:
        if not H6B_OUT_PATH.exists():
            self.skipTest("observations_semantics_h6b_qwen_multisite.json not yet generated")
        data = json.loads(H6B_OUT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], "nerune-semantics-h6b-qwen-multisite-v1")

        # Exact multi-position KV-cache parity (< 1e-4) and 100% base IOI accuracy
        self.assertLess(data["parity_s2_max_diff"], 1e-4)
        self.assertLess(data["parity_end_max_diff"], 1e-4)
        self.assertAlmostEqual(data["train_base_acc"], 1.0)
        self.assertAlmostEqual(data["test_base_acc"], 1.0)

        # Exp 1: Multi-layer END-only clamping improves IIA over single L19 (0.583 -> 0.750)
        # but leaves a hard END-only residual (rho >= 0.25, top1 <= 0.25)
        end_single_r8 = data["exp1_multilayer_end"]["single_L19"]["rank_sweep"][-1]["causal_svd"]
        end_band_r8 = data["exp1_multilayer_end"]["band_L15_to_L21"]["rank_sweep"][-1]["causal_svd"]
        self.assertAlmostEqual(end_single_r8["iia_pair_binary"], 14.0 / 24.0, places=6)
        self.assertGreater(end_band_r8["iia_pair_binary"], end_single_r8["iia_pair_binary"])
        self.assertLessEqual(end_band_r8["iia_top1_exact"], 0.25)

        # Exp 2: Sharp upstream S2 bottleneck at L13 (L13 > 0.7, drops to 0.0 at L14 after S-Inhibition read)
        s2 = data["exp2_upstream_s2"]
        self.assertEqual(s2["best_s2_layer"], 13)
        scan_by_l = {row["layer"]: row["rank2_causal_svd"]["iia_pair_binary"] for row in s2["layer_scan_r2"]}
        self.assertGreaterEqual(scan_by_l[13], 0.75)
        self.assertAlmostEqual(scan_by_l[14], 0.0)
        # Full d=896 swap at (L13, S2) achieves exact 1.0 pair & full-vocab top-1 transfer with 0% source leak
        full_s2 = s2["best_s2_full_d_model_swap"]
        self.assertAlmostEqual(full_s2["iia_pair_binary"], 1.0)
        self.assertAlmostEqual(full_s2["iia_top1_exact"], 1.0)
        self.assertAlmostEqual(full_s2["src_beats_base_pair_rate"], 0.0)

        # Exp 3: Joint 2-site cut (L13, S2) + (L19, END) at rank r=4 reduces rho 10x (0.417 -> 0.0417)
        best = data["best_overall_contract"]
        self.assertEqual(best["intervention"], "joint:S2_best_plus_END_L19")
        self.assertEqual(best["rank_r"], 4)
        self.assertGreaterEqual(best["causal_svd"]["iia_pair_binary"], 23.0 / 24.0 - 1e-9)
        self.assertLessEqual(best["causal_svd"]["residual_rho_pair"], 1.0 / 24.0 + 1e-9)
        self.assertGreaterEqual(best["causal_svd"]["iia_top1_exact"], 0.5)
        self.assertAlmostEqual(best["causal_svd"]["src_beats_base_pair_rate"], 0.0)
        self.assertAlmostEqual(best["causal_svd"]["src_argmax_rate"], 0.0)
        self.assertAlmostEqual(best["random_control"]["iia_pair_binary"], 0.0)


if __name__ == "__main__":
    unittest.main()
