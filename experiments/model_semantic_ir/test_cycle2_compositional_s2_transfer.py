"""Offline unit tests for Cycle 2 Track B: Label-Free S2 Purity Gate & Compositional Transfer.

Runs 100% offline in CI (zero large model weight files required):
  1. Verifies the balanced 2x2 factorial 40-prompt & 16-unseen-prompt corpora (zero overlap).
  2. Verifies synthetic label-free self-audit purity gate (`evaluate_label_free_blind_purity_gate`):
     clean bimodal graph passes (`cut >= 0.70`, `split_half >= 0.85`), noisy/random graph fails!
  3. Verifies synthetic 100%-blind orthogonal deflation (`evaluate_blind_deflated_pc1_v2`) recovers
     an orthogonal second factor V2 cleanly after deflating V1.
  4. Verifies exact biorthogonal output-channel dual basis (`compute_biorthogonal_output_vectors`):
     even when raw unembedding vectors have cosine > 0.93, `R^T W` is diagonal (zero crosstalk)
     and satisfies zero-mean constraint when `zero_mean=True`.
  5. Verifies oblique-subspace commutativity anti-overclaim fails closed in Python (& Rust).
  6. Validates ALL frozen real-checkpoint invariants in
     `observations_cycle2_s2_compositional_transfer.json`.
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

from common_semantic_ir import RejectionCode, verify_common_ir_document  # noqa: E402
from run_cycle2_compositional_s2_transfer import (  # noqa: E402
    DEFAULT_CYCLE2_S2_OUT,
    audit_oblique_commutativity_negative_boundary,
    build_factorial_corpora,
    compute_biorthogonal_output_vectors,
    evaluate_blind_deflated_pc1_v2,
    evaluate_label_free_blind_purity_gate,
)


class TestCycle2CompositionalS2Transfer(unittest.TestCase):
    def test_factorial_corpora_balanced_and_disjoint(self) -> None:
        c = build_factorial_corpora()
        self.assertEqual(len(c["unlab_prompts"]), 40)
        self.assertEqual(len(c["unseen_16"]), 16)
        # Exact 10 prompts per (pos, gender) cell in train, 4 per cell in unseen
        for p in (0, 1):
            for g in (0, 1):
                cnt_tr = int(np.sum((c["sealed_pos"] == p) & (c["sealed_gender"] == g)))
                self.assertEqual(cnt_tr, 10)
                cnt_te = sum(1 for u in c["unseen_16"] if u["pos"] == p and u["gender"] == g)
                self.assertEqual(cnt_te, 4)
        self.assertEqual(
            len(set(c["unlab_prompts"]).intersection(u["prompt"] for u in c["unseen_16"])), 0
        )

    def test_synthetic_label_free_purity_gate_separates_clean_vs_noisy(self) -> None:
        rng = np.random.default_rng(7)
        n, d = 40, 16
        z_true = np.array([0] * 20 + [1] * 20, dtype=np.int64)
        u1 = np.zeros(d, dtype=np.float64)
        u1[0] = 1.0
        vecs = rng.normal(0.0, 0.2, size=(n, d)) + np.outer(2.0 * z_true - 1.0, 3.0 * u1)

        # Clean connected causal graph (100 hi + 100 lo pairs matching z_true)
        clean_hi = [(i, j) for i in range(20) for j in range(20, 40)][:100]
        clean_lo = [(i, j) for i in range(20) for j in range(i + 1, 20)][:50] + [
            (i, j) for i in range(20, 40) for j in range(i + 1, 40)
        ][:50]
        res_clean = evaluate_label_free_blind_purity_gate(vecs, clean_hi, clean_lo)
        self.assertTrue(res_clean["gate_record"]["gate_passed"])
        self.assertGreaterEqual(res_clean["gate_record"]["causal_cut_score"], 0.95)
        self.assertGreaterEqual(res_clean["gate_record"]["split_half_agreement"], 0.95)

        # Noisy random causal graph -> must fail label-free purity gate!
        noisy_hi = [(int(rng.integers(0, n)), int(rng.integers(0, n))) for _ in range(100)]
        noisy_hi = [(i, j) for i, j in noisy_hi if i != j]
        noisy_lo = [(int(rng.integers(0, n)), int(rng.integers(0, n))) for _ in range(100)]
        noisy_lo = [(i, j) for i, j in noisy_lo if i != j]
        res_noisy = evaluate_label_free_blind_purity_gate(vecs, noisy_hi, noisy_lo)
        self.assertFalse(res_noisy["gate_record"]["gate_passed"])

    def test_synthetic_blind_orthogonal_deflation_recovers_v2(self) -> None:
        rng = np.random.default_rng(13)
        n, d = 40, 16
        z1 = np.array([i % 2 for i in range(n)], dtype=np.int64)
        z2 = np.array([(i // 2) % 2 for i in range(n)], dtype=np.int64)
        u1 = np.zeros(d, dtype=np.float64)
        u2 = np.zeros(d, dtype=np.float64)
        u1[0] = 1.0
        u2[1] = 1.0
        vecs = (
            rng.normal(0.0, 0.15, size=(n, d))
            + np.outer(2.0 * z1 - 1.0, 4.0 * u1)
            + np.outer(2.0 * z2 - 1.0, 2.5 * u2)
        )
        out = evaluate_blind_deflated_pc1_v2(vecs, u1, n_splits=5)
        acc_direct = float(np.mean(out["z2_blind"] == z2))
        acc_flip = float(np.mean((1 - out["z2_blind"]) == z2))
        self.assertEqual(max(acc_direct, acc_flip), 1.0)
        self.assertEqual(out["split_half_agreement"], 1.0)
        self.assertLess(abs(float(np.dot(out["u2_blind"], u1))), 1e-10)

    def test_biorthogonal_output_basis_eliminates_high_cosine_crosstalk(self) -> None:
        rng = np.random.default_rng(99)
        d = 64
        shared = rng.normal(size=d)
        shared /= np.linalg.norm(shared)
        # Four heavily clustered "Greek-letter-like" embeddings (off-diag cosine > 0.90)
        raw_es = [shared + 0.03 * rng.normal(size=d) for _ in range(4)]
        norm_w = rng.uniform(0.5, 3.0, size=d)

        dual_ws, max_raw_cos = compute_biorthogonal_output_vectors(raw_es, norm_w, zero_mean=True)
        self.assertGreater(max_raw_cos, 0.85)
        r_mat = np.stack([norm_w * e - np.mean(norm_w * e) for e in raw_es], axis=1)
        w_mat = np.stack([w.astype(np.float64) for w in dual_ws], axis=1)
        # Zero-mean property for LayerNorm invariance
        self.assertLess(float(np.max(np.abs(np.mean(w_mat, axis=0)))), 1e-6)
        # Exact diagonal readout R^T W (zero off-diagonal crosstalk!)
        resp = r_mat.T @ w_mat
        diag = np.diag(resp)
        offdiag = resp - np.diag(diag)
        self.assertTrue(np.all(diag > 0.1))
        self.assertLess(float(np.max(np.abs(offdiag))), 1e-5)

    def test_oblique_commutativity_boundary_rejects_fail_closed(self) -> None:
        b = audit_oblique_commutativity_negative_boundary()
        self.assertFalse(b["python_accepted"])
        self.assertTrue(b["python_expected_code_present"])
        if b["rust_verified"].get("available"):
            self.assertFalse(b["rust_verified"]["valid"])
            self.assertTrue(b["rust_expected_code_present"])

    def test_frozen_cycle2_compositional_observations_integrity(self) -> None:
        self.assertTrue(
            DEFAULT_CYCLE2_S2_OUT.is_file(),
            "observations_cycle2_s2_compositional_transfer.json missing",
        )
        doc = json.loads(DEFAULT_CYCLE2_S2_OUT.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "nerune-cycle2-compositional-s2-transfer-v1")

        # 1. Label-free purity gate separates Qwen2.5 (PASS, 100%) vs GPT-2 (QUARANTINED, 82.5%)
        sq = doc["sources"]["qwen2.5_0.5b"]
        sg = doc["sources"]["gpt2_small"]
        self.assertTrue(sq["part1_blind_self_audit"]["baseline_gate_record"]["gate_passed"])
        self.assertEqual(sq["part1_blind_self_audit"]["baseline_unsealed_purity"], 1.0)
        self.assertTrue(sq["part1_blind_self_audit"]["claim_transfer_ready_python_valid"])
        if sq["part1_blind_self_audit"]["claim_transfer_ready_rust"].get("available"):
            self.assertTrue(sq["part1_blind_self_audit"]["claim_transfer_ready_rust"]["valid"])

        self.assertFalse(sg["part1_blind_self_audit"]["baseline_gate_record"]["gate_passed"])
        self.assertLess(sg["part1_blind_self_audit"]["baseline_unsealed_purity"], 0.85)
        self.assertFalse(sg["part1_blind_self_audit"]["claim_transfer_ready_python_valid"])
        self.assertTrue(
            any(
                RejectionCode.REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY.value in e
                for e in sg["part1_blind_self_audit"]["claim_transfer_ready_python_errors"]
            )
        )
        if sg["part1_blind_self_audit"]["claim_transfer_ready_rust"].get("available"):
            self.assertFalse(sg["part1_blind_self_audit"]["claim_transfer_ready_rust"]["valid"])
            self.assertIn(
                RejectionCode.REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY.value,
                sg["part1_blind_self_audit"]["claim_transfer_ready_rust"]["rejection_codes"],
            )
        # Honestly quarantined audit spec is valid
        self.assertTrue(sg["part1_blind_self_audit"]["honest_status_python_valid"])

        # 2. Both V1 & V2 discovered 100% blind on Qwen2.5-0.5B!
        q2v = sq["part2_two_var_extraction"]
        self.assertEqual(q2v["v1_mode"], "blind_label_free_causal_graph")
        self.assertEqual(q2v["v2_mode"], "blind_orthogonal_deflation_pc1")
        self.assertEqual(q2v["v1_unsealed_purity"], 1.0)
        self.assertEqual(q2v["v2_unsealed_purity"], 1.0)
        self.assertTrue(verify_common_ir_document(q2v["comp_spec_doc"])["valid"])

        # 3. Cross-model compositional transfers (3 heterogeneous directions)
        trs = doc["compositional_transfers"]
        self.assertEqual(len(trs), 3)
        for tr in trs:
            self.assertTrue(tr["read_only_base_weights_verified"])
            mod = tr["parallel_modular_linking_biorthogonal"]
            self.assertEqual(mod["independent_unlink_both_max_abs_diff"], 0.0)
            self.assertEqual(mod["independent_unlink_a_preserves_b_max_diff"], 0.0)
            self.assertEqual(mod["independent_unlink_b_preserves_a_max_diff"], 0.0)
            self.assertLess(mod["modular_commutativity_max_abs_logit_diff"], 1e-4)
            self.assertEqual(mod["invariance_I_top1_flips"], 0)
            # Biorthogonal writes strictly reduce crosstalk vs naive raw unembed writes!
            naive = tr["naive_raw_unembed_modular_ablation"]
            self.assertLess(
                mod["pos_only_gender_margin_max_crosstalk"],
                naive["pos_only_gender_margin_max_crosstalk"] * 0.15,
            )
            self.assertTrue(verify_common_ir_document(tr["s2_parallel_composition_contract"]["doc"])["valid"])

        # Primary 100%-blind Qwen2.5 -> GPT-2 Small achieves 100% 4-way modular & 0.0 OOD delta PPL!
        q2g = next(t for t in trs if t["transfer_direction"] == "qwen2.5_0.5b -> gpt2_small")
        self.assertEqual(q2g["parallel_modular_linking_biorthogonal"]["composed_ab_4way_factorized_joint_acc"], 1.0)
        self.assertEqual(q2g["parallel_modular_linking_biorthogonal"]["ood_prose_delta_ppl"], 0.0)
        self.assertGreaterEqual(q2g["conjunctive_4state_readout"]["four_way_argmax_acc"], 0.90)
        self.assertEqual(q2g["conjunctive_4state_readout"]["ood_prose_delta_ppl"], 0.0)
        self.assertTrue(q2g["shared_output_collision_boundary"]["channel_interference_confirmed"])

        # Reverse GPT-2 -> Qwen2.5 achieves 100% modular AND 100% 4-way conjunctive full-vocab Top-1!
        g2q = next(t for t in trs if t["transfer_direction"] == "gpt2_small -> qwen2.5_0.5b")
        self.assertEqual(g2q["parallel_modular_linking_biorthogonal"]["composed_ab_4way_factorized_joint_acc"], 1.0)
        self.assertEqual(g2q["conjunctive_4state_readout"]["four_way_argmax_acc"], 1.0)
        self.assertEqual(g2q["conjunctive_4state_readout"]["full_vocab_top1_acc"], 1.0)

        # SmolLM2-135M capacity control recovers mod_gen=1.0 via biorthogonal writes while POS stays at 0.5
        q2s = next(t for t in trs if t["transfer_direction"] == "qwen2.5_0.5b -> smollm2_135m")
        self.assertEqual(q2s["naive_raw_unembed_modular_ablation"]["composed_ab_gen_pair_acc"], 0.5)
        self.assertEqual(q2s["parallel_modular_linking_biorthogonal"]["composed_ab_gen_pair_acc"], 1.0)
        self.assertEqual(q2s["parallel_modular_linking_biorthogonal"]["composed_ab_pos_pair_acc"], 0.5)


if __name__ == "__main__":
    unittest.main()
