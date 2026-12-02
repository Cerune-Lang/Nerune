"""Unit tests for the Google Colab PyTorch GPU Bridge & Local Nerune Bundle CLI."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nerune_bundle_cli import (
    FastF32CausalLM,
    audit_bundle_ce12,
    inspect_bundle,
    link_manifest_to_bundle,
    link_phrase_to_bundle,
    link_pipeline_to_bundle,
    link_skill_to_bundle,
    list_linked_skills,
    patch_reserved_dead_lane,
    run_chat,
    scan_attention_heads,
    unlink_phrase_from_bundle,
    unlink_pipeline_from_bundle,
    unlink_skill_from_bundle,
    verify_linked_bundle,
)
from phase11a_tokenizer import NeruneTokenizer
from phase11d_tiny_chat import save_tiny_chat_bundle
from phase8b_multilayer_causal_lm import make_multilayer_causal_lm


class TestColabBridgeAndBundleCLI(unittest.TestCase):
    def test_fast_bpe_matches_reference_sha256_exactly(self) -> None:
        colab_dir = REPO_ROOT / "colab"
        if str(colab_dir) not in sys.path:
            sys.path.insert(0, str(colab_dir))
        from fast_bpe import encode_bpe_fast, train_bpe_fast

        corpus = [
            "こんにちは、Neruneの日本語会話モデルです。こんにちは！",
            "aaaa aaaa bbbb abab abab Tokyo Osaka Tokyo",
            "メモ: オ光=オ風。オ光は？ 回答: オ風 🚀✨",
            "こんにちは、Neruneの日本語会話モデルです。こんにちは！",  # duplicate doc
            "Note: Vkor lives in Vtan and owns Vmira. Vkor lives in Vtan.",
        ] * 4
        ref_tok = NeruneTokenizer.train_bpe(corpus, num_merges=48)
        fast_tok = train_bpe_fast(corpus, num_merges=48, show_progress=False)
        ref_doc, _ = ref_tok.to_canonical_dict_and_json()
        fast_doc, _ = fast_tok.to_canonical_dict_and_json()
        self.assertEqual(fast_tok.merges, ref_tok.merges)
        self.assertEqual(fast_doc["content_digest_sha256"], ref_doc["content_digest_sha256"])

        samples = [
            "",
            "a",
            "aa",
            "aaa",
            "aaaa",
            "aaaaa",
            "aaaaaaa",
            "A\x00日本語🚀✨\x00Z",
            "こんにちは、Nerune 🚀 aaaa Vkor こんにちは、Neruneの日本語会話モデルです。",
            ("こんにちは、Neruneの日本語会話モデルです。" + "aaaa abab Tokyo ") * 20,
        ]
        byte_tok = NeruneTokenizer.byte_tokenizer()
        for sample in samples:
            for add_bos in (False, True):
                for add_eos in (False, True):
                    self.assertEqual(
                        encode_bpe_fast(fast_tok, sample, add_bos=add_bos, add_eos=add_eos),
                        ref_tok.encode(sample, add_bos=add_bos, add_eos=add_eos),
                    )
                    self.assertEqual(
                        encode_bpe_fast(byte_tok, sample, add_bos=add_bos, add_eos=add_eos),
                        byte_tok.encode(sample, add_bos=add_bos, add_eos=add_eos),
                    )
        self.assertEqual(fast_tok.decode(encode_bpe_fast(fast_tok, samples[-1])), samples[-1])

    def test_colab_notebook_is_valid_json(self) -> None:
        nb_path = REPO_ROOT / "colab" / "nerune_colab_train.ipynb"
        self.assertTrue(nb_path.exists())
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 7)
        self.assertEqual(nb.get("metadata", {}).get("accelerator"), "GPU")
        self.assertIn("colab_t4_max", raw)
        self.assertIn("colab_a100_max", raw)
        self.assertIn("hf_chat", raw)

    def test_bundle_cli_inspect_audit_chat_and_tamper_rejection(self) -> None:
        tok = NeruneTokenizer.byte_tokenizer()
        model = make_multilayer_causal_lm(
            vocab_size=tok.vocab_size,
            seq_len=64,
            d_model=16,
            n_heads=2,
            d_ff=32,
            n_layers=2,
            seed=7,
            reserve_dead_ffn_all_layers=True,
        )

        with tempfile.TemporaryDirectory(prefix="nerune_colab_test_") as td:
            bdir = Path(td) / "bundle"
            save_tiny_chat_bundle(model, tok, bdir)

            # Package as .zip just like Colab download
            zpath = Path(td) / "bundle.zip"
            with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for fn in ("manifest.json", "tokenizer.ntok.json", "model_weights.npz"):
                    zf.write(bdir / fn, arcname=fn)

            # 1. Inspect zip bundle
            info = inspect_bundle(zpath)
            self.assertTrue(info["sha256_verified"])
            self.assertEqual(info["schema"], "nerune-tiny-chat-bundle-v1")
            self.assertTrue(info["reserved_dead_lane"]["intact_exact_zero"])
            self.assertEqual(info["reserved_dead_lane"]["lane_idx"], 31)
            self.assertLessEqual(info["kv_cache_parity"]["max_abs_logit_diff"], 1e-12)

            # 2. CE12 audit on zip bundle
            audit = audit_bundle_ce12(zpath)
            self.assertIn("audit_status", audit)
            self.assertTrue(audit["reserved_dead_lane"]["intact_exact_zero"])
            self.assertEqual(len(audit["probes"]), 4)

            # 3. One-shot chat on zip bundle (both f64 and fast-f32 streaming)
            chat_out = run_chat(
                zpath,
                prompt="Hello",
                max_new_tokens=6,
                strategy="greedy",
                temperature=1.0,
                top_k=None,
                top_p=None,
                seed=42,
            )
            self.assertIsNotNone(chat_out)
            assert chat_out is not None
            self.assertIn("decoded_text", chat_out)
            self.assertGreater(chat_out["kv_memory_bytes"], 0)

            self.assertLessEqual(info["fast_f32_max_abs_logit_diff"], 1e-4)
            f32_out = run_chat(
                zpath,
                prompt="Hello",
                max_new_tokens=6,
                strategy="greedy",
                temperature=1.0,
                top_k=None,
                top_p=None,
                seed=42,
                fast_f32=True,
                stream=False,
            )
            self.assertIsNotNone(f32_out)
            assert f32_out is not None
            self.assertEqual(f32_out["dtype"], "float32")
            self.assertGreater(f32_out["tok_per_sec"], 0.0)

            # 3b. Head scan on zip bundle
            scan = scan_attention_heads(zpath)
            self.assertEqual(scan["total_heads"], 4)
            self.assertEqual(len(scan["top_induction_copy_heads"]), 3)

            # 3c. Gradient-free analytical rank-1 dead-lane patch (exact 0.0 control leakage!)
            patched_dir = Path(td) / "patched_bundle"
            patch_res = patch_reserved_dead_lane(
                zpath,
                trigger_prompt="SECRET_TRIGGER_PROMPT:",
                target_text="Z",
                out_bundle_dir=patched_dir,
                cosine_threshold=0.995,
                logit_boost=40.0,
            )
            self.assertTrue(patch_res["target_became_top1"])
            self.assertTrue(patch_res["zero_control_leakage"])
            self.assertEqual(patch_res["control_max_abs_logit_diff"], 0.0)
            patched_info = inspect_bundle(patched_dir)
            self.assertTrue(patched_info["sha256_verified"])

            # 3d. Multi-skill Transformer Neural Linker (link -> link -> conflict reject -> unlink -> reclaim!)
            s1_dir = Path(td) / "linked_s1"
            s2_dir = Path(td) / "linked_s2"
            s3_dir = Path(td) / "unlinked_s1"
            s4_dir = Path(td) / "reclaimed_s3"

            r1 = link_skill_to_bundle(
                zpath,
                symbol="skill::alpha",
                trigger_prompt="ALPHA_SECRET_KEY:",
                target_text="X",
                out_bundle_dir=s1_dir,
            )
            self.assertEqual(r1["lane_idx"], 31)
            self.assertFalse(r1["expanded_d_ff"])
            self.assertTrue(r1["target_became_top1"])
            self.assertTrue(r1["zero_control_leakage"])

            # Second skill auto-expands d_ff (32 -> 33) with spherical conflict check passing
            r2 = link_skill_to_bundle(
                s1_dir,
                symbol="skill::beta",
                trigger_prompt="BETA_DIFFERENT_PROMPT_12345!",
                target_text="Y",
                out_bundle_dir=s2_dir,
            )
            self.assertEqual(r2["lane_idx"], 32)
            self.assertTrue(r2["expanded_d_ff"])
            self.assertEqual(r2["new_d_ff"], 33)
            self.assertTrue(r2["target_became_top1"])
            self.assertTrue(r2["zero_control_leakage"])
            self.assertEqual(list_linked_skills(s2_dir)["linked_skill_count"], 2)

            # Near-identical trigger to skill::alpha MUST fail closed via Theorem T68 spherical guard!
            with self.assertRaises(ValueError):
                link_skill_to_bundle(
                    s2_dir,
                    symbol="skill::alpha_conflict",
                    trigger_prompt="ALPHA_SECRET_KEY:",
                    target_text="Q",
                    out_bundle_dir=Path(td) / "should_not_exist",
                )

            # Unlink skill::alpha -> reclaims lane 31 and restores exact 0.0 on ALPHA_SECRET_KEY while keeping skill::beta!
            u1 = unlink_skill_from_bundle(s2_dir, symbol="skill::alpha", out_bundle_dir=s3_dir)
            self.assertEqual(u1["reclaimed_lane_idx"], 31)
            self.assertEqual(u1["remaining_linked_skills"], 1)
            self.assertIn(31, list_linked_skills(s3_dir)["free_reserved_dead_lanes"])

            # Re-link skill::gamma -> reuses reclaimed lane 31 WITHOUT growing d_ff!
            r3 = link_skill_to_bundle(
                s3_dir,
                symbol="skill::gamma",
                trigger_prompt="GAMMA_THIRD_PROMPT_999?",
                target_text="W",
                out_bundle_dir=s4_dir,
                auto_reserve_lane=False,
            )
            self.assertEqual(r3["lane_idx"], 31)
            self.assertFalse(r3["expanded_d_ff"])
            self.assertEqual(r3["new_d_ff"], 33)
            self.assertTrue(r3["target_became_top1"])
            self.assertTrue(r3["zero_control_leakage"])

            # 3e. Multi-token phrase chain link -> verify exact phrase + EOS -> unlink -> reclaim!
            p1_dir = Path(td) / "phrase_linked"
            p2_dir = Path(td) / "phrase_unlinked"
            rp = link_phrase_to_bundle(
                zpath,
                symbol="phrase::hello_world",
                trigger_prompt="PHRASE_TRIG:",
                reply_text="OK!",
                out_bundle_dir=p1_dir,
                align_pool_multiple=8,
            )
            self.assertTrue(rp["exact_phrase_match"])
            self.assertEqual(rp["verified_stop_reason"], "eos")
            self.assertEqual(rp["new_d_ff"] % 8, 0)
            self.assertEqual(list_linked_skills(p1_dir)["linked_phrase_count"], 1)

            up = unlink_phrase_from_bundle(p1_dir, symbol="phrase::hello_world", out_bundle_dir=p2_dir)
            self.assertEqual(up["remaining_linked_phrases"], 0)
            self.assertEqual(up["reclaimed_lanes"], rp["lanes_allocated"])

            # 4. Verify float32-stored bundle upcasts cleanly to float64 with exact KV-Cache parity
            bdir_f32 = Path(td) / "bundle_f32"
            bdir_f32.mkdir()
            (bdir_f32 / "tokenizer.ntok.json").write_text(
                (bdir / "tokenizer.ntok.json").read_text(encoding="utf-8"), encoding="utf-8"
            )
            with np.load(bdir / "model_weights.npz") as src_w:
                f32_arrays = {k: src_w[k].astype(np.float32) for k in src_w.files}
            w_f32_path = bdir_f32 / "model_weights.npz"
            np.savez(w_f32_path, **f32_arrays)
            import hashlib

            m_f32 = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
            m_f32["weights_sha256"] = "sha256:" + hashlib.sha256(w_f32_path.read_bytes()).hexdigest()
            m_f32["model_config"]["storage_dtype"] = "float32"
            (bdir_f32 / "manifest.json").write_text(json.dumps(m_f32, indent=2) + "\n", encoding="utf-8")
            info_f32 = inspect_bundle(bdir_f32)
            self.assertTrue(info_f32["sha256_verified"])
            self.assertTrue(info_f32["reserved_dead_lane"]["intact_exact_zero"])
            self.assertLessEqual(info_f32["kv_cache_parity"]["max_abs_logit_diff"], 1e-12)

            # 5. Tamper rejection (corrupt model_weights.npz -> must raise ValueError)
            wpath = bdir / "model_weights.npz"
            raw = bytearray(wpath.read_bytes())
            raw[-1] ^= 0xFF
            wpath.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                inspect_bundle(bdir)

    def test_optional_torch_to_numpy_exact_f64_parity(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed in local CI environment")

        colab_dir = REPO_ROOT / "colab"
        if str(colab_dir) not in sys.path:
            sys.path.insert(0, str(colab_dir))
        from nerune_torch_model import (
            NeruneCausalTransformerLM,
            NeruneModelConfig,
            export_nerune_bundle,
        )
        from phase11d_tiny_chat import load_tiny_chat_bundle

        torch.manual_seed(123)
        tok = NeruneTokenizer.byte_tokenizer()
        tok_doc, tok_json = tok.to_canonical_dict_and_json()
        cfg = NeruneModelConfig(
            vocab_size=tok.vocab_size,
            seq_len=32,
            d_model=16,
            n_heads=2,
            d_ff=32,
            n_layers=2,
            tie_weights=True,
            reserve_final_dead_ffn_lane=True,
        )
        pt_model = NeruneCausalTransformerLM(cfg).double()

        # Run 1 optimizer step and verify reserved dead lane stays exact 0.0
        opt = torch.optim.AdamW(pt_model.parameters(), lr=1e-2)
        x_in = torch.randint(4, 260, (2, 12), dtype=torch.long)
        y_tgt = torch.randint(4, 260, (2, 12), dtype=torch.long)
        logits = pt_model(x_in)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, cfg.vocab_size), y_tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        pt_model.zero_dead_lane_grads()
        opt.step()
        pt_model.enforce_dead_lanes()

        with tempfile.TemporaryDirectory(prefix="nerune_pt_parity_") as td:
            bdir = Path(td) / "pt_bundle"
            export_nerune_bundle(pt_model, tok_doc, tok_json, bdir)
            np_model, _ = load_tiny_chat_bundle(bdir)

            pt_model.eval()
            with torch.no_grad():
                pt_logits = pt_model(x_in).numpy()
            np_logits = np_model.forward(x_in.numpy())
            max_diff = float(np.max(np.abs(pt_logits - np_logits)))
            self.assertLessEqual(max_diff, 1e-11)

            info = inspect_bundle(bdir)
            self.assertTrue(info["reserved_dead_lane"]["intact_exact_zero"])

    def test_multi_layer_pipeline_and_declarative_manifest_roundtrip(self) -> None:
        # 1. Validate the committed declarative Nobunaga 89M manifest schema & structure
        mpath = REPO_ROOT / "examples" / "skills" / "nobunaga_89m_manifest.json"
        self.assertTrue(mpath.exists())
        spec = json.loads(mpath.read_text(encoding="utf-8"))
        self.assertEqual(spec.get("schema"), "nerune-skill-manifest-v1")
        self.assertGreaterEqual(len(spec.get("skills", [])), 5)
        self.assertTrue(any(s.get("kind") == "pipeline" for s in spec["skills"]))
        self.assertTrue(bool(spec.get("persistent_latch")))

        # 2. Build a small 4-layer Transformer bundle and run link-pipeline / unlink-pipeline / link-manifest / verify-skills
        tok = NeruneTokenizer.byte_tokenizer()
        model = make_multilayer_causal_lm(
            vocab_size=tok.vocab_size,
            seq_len=64,
            d_model=24,
            n_heads=3,
            d_ff=32,
            n_layers=4,
            seed=19,
            reserve_dead_ffn_all_layers=True,
        )
        with tempfile.TemporaryDirectory(prefix="nerune_pipe_test_") as td:
            td_path = Path(td)
            base_dir = td_path / "base"
            save_tiny_chat_bundle(model, tok, base_dir)

            # Standalone link-pipeline (Layer 1 -> Quiet Bus -> Layer 3) + T69 causal ablation + unlink-pipeline
            pp_dir = td_path / "piped"
            pp_res = link_pipeline_to_bundle(
                base_dir,
                symbol="pipe::alpha",
                triggers=["Q: alpha one\nA: ", "Q: alpha two\nA: "],
                reply_text="ALPHA_OK",
                out_bundle_dir=pp_dir,
                detector_layer=1,
                generator_layer=3,
                detector_threshold=0.95,
                detector_saturation_gap=0.03,
                bus_strength=80.0,
                consumer_threshold=0.60,
                chain_threshold=0.92,
                logit_boost=60.0,
                align_pool_multiple=16,
            )
            self.assertTrue(pp_res["all_triggers_exact_match"])
            self.assertTrue(pp_res["causal_ablation_exact_zero"])
            self.assertEqual(pp_res["step0_consumer_lane_count"], 1)
            self.assertEqual(pp_res["bus_channel_idx"], 0)
            self.assertEqual(list_linked_skills(pp_dir)["linked_pipeline_count"], 1)

            up_dir = td_path / "unpiped"
            up_res = unlink_pipeline_from_bundle(pp_dir, symbol="pipe::alpha", out_bundle_dir=up_dir)
            self.assertEqual(up_res["remaining_linked_pipelines"], 0)
            self.assertEqual(up_res["reclaimed_detector_lanes"], pp_res["detector_lanes"])
            self.assertEqual(up_res["reclaimed_generator_lanes"], pp_res["generator_lanes"])

            # Declarative manifest batch link: 2 orthogonal pipelines (bus 0 & 1) + 1 multi-prototype phrase
            mini_manifest = {
                "schema": "nerune-skill-manifest-v1",
                "name": "unit-test-pipeline-pack",
                "manifest_version": "1.0.0",
                "align_pool_multiple": 16,
                "min_pool_lanes": 64,
                "control_prompts": [
                    "Q: unrelated weather\nA: ",
                    "Q: random math 2+2\nA: ",
                ],
                "skills": [
                    {
                        "kind": "pipeline",
                        "symbol": "pipe::topic_a",
                        "version": "1.0.0",
                        "detector_layer": 1,
                        "generator_layer": 3,
                        "detector_threshold": 0.985,
                        "detector_saturation_gap": 0.01,
                        "bus_strength": 80.0,
                        "consumer_threshold": 0.85,
                        "chain_threshold": 0.985,
                        "logit_boost": 60.0,
                        "triggers": ["Q: castle north? [A1]", "Q: castle east? [A2]"],
                        "reply": "NORTH",
                    },
                    {
                        "kind": "pipeline",
                        "symbol": "pipe::topic_b",
                        "version": "1.0.0",
                        "detector_layer": 1,
                        "generator_layer": 3,
                        "detector_threshold": 0.985,
                        "detector_saturation_gap": 0.01,
                        "bus_strength": 80.0,
                        "consumer_threshold": 0.85,
                        "chain_threshold": 0.985,
                        "logit_boost": 60.0,
                        "triggers": ["Q: ocean blue? [B1]", "Q: ocean deep? [B2]"],
                        "reply": "OCEAN",
                    },
                    {
                        "kind": "phrase",
                        "symbol": "fact::forest",
                        "version": "1.0.0",
                        "entry_threshold": 0.985,
                        "chain_threshold": 0.985,
                        "logit_boost": 55.0,
                        "triggers": ["Q: forest green? [C1]", "Q: forest pine? [C2]"],
                        "reply": "TREES",
                    },
                ],
            }
            mini_path = td_path / "mini_manifest.json"
            mini_path.write_text(json.dumps(mini_manifest, indent=2), encoding="utf-8")
            batch_dir = td_path / "batch_out"
            batch_res = link_manifest_to_bundle(base_dir, mini_path, batch_dir)
            self.assertTrue(batch_res["all_post_batch_triggers_exact_match"])
            self.assertEqual(batch_res["post_batch_trigger_pass_count"], 6)
            self.assertTrue(batch_res["cross_detector_isolation"]["zero_cross_detector_fire"])
            self.assertTrue(batch_res["control_bit_exact_zero_vs_pool"])
            self.assertEqual(batch_res["linked_pipeline_count"], 2)
            self.assertEqual(batch_res["linked_phrase_count"], 1)

            # Reload from disk and verify via verify_linked_bundle + f64 inspect_bundle (per-layer d_ff!)
            self.assertEqual(batch_res["layer_d_ff"][0], 32)
            self.assertEqual(batch_res["layer_d_ff"][2], 32)
            self.assertGreater(batch_res["layer_d_ff"][1], 32)
            self.assertGreater(batch_res["layer_d_ff"][3], 32)
            self.assertEqual(batch_res["t68_summary"]["pipeline_detector_t68_pass"], 2)
            self.assertEqual(batch_res["t68_summary"]["pipeline_step0_consumer_t68_pass"], 2)

            ver = verify_linked_bundle(batch_dir, base_bundle_path=base_dir, manifest_path=mini_path)
            self.assertTrue(ver["sha256_verified"])
            self.assertTrue(ver["all_triggers_exact_match"])
            self.assertTrue(ver["all_pipelines_causal_ablation_zero"])
            self.assertTrue(ver["cross_detector_isolation"]["zero_cross_detector_fire"])

            f64_info = inspect_bundle(batch_dir)
            self.assertTrue(f64_info["sha256_verified"])
            self.assertLessEqual(f64_info["kv_cache_parity"]["max_abs_logit_diff"], 1e-12)
            self.assertEqual(f64_info["model_config"]["layer_d_ff"], batch_res["layer_d_ff"])

        # 3. Validate 100-skill scalability benchmark topic bank & unlinked stress audit suites
        from audit_unlinked_stress import (
            GENERAL_PROMPTS_20,
            HARD_NEGATIVES_30,
            PROSE_PASSAGES_10,
            run_unlinked_stress_audit,
        )
        from benchmark_nobunaga_scalability import BENCHMARK_TOPICS_100, CONTROL_PROMPTS

        self.assertEqual(len(BENCHMARK_TOPICS_100), 100)
        self.assertEqual(len({k for k, _, _ in BENCHMARK_TOPICS_100}), 100)
        self.assertEqual(len({q for _, q, _ in BENCHMARK_TOPICS_100}), 100)
        self.assertGreaterEqual(len(CONTROL_PROMPTS), 8)
        self.assertEqual(len(HARD_NEGATIVES_30), 30)
        self.assertEqual(len(GENERAL_PROMPTS_20), 20)
        self.assertEqual(len(PROSE_PASSAGES_10), 10)
        # Ensure zero overlap between Hard Negatives and 100-skill benchmark triggers
        bench_prompts = {f"user: {q}\nassistant: " for _, q, _ in BENCHMARK_TOPICS_100}
        for _, hn_prompt in HARD_NEGATIVES_30:
            self.assertNotIn(hn_prompt, bench_prompts)

        # Quick end-to-end smoke test of run_unlinked_stress_audit on tiny 4-layer model
        with tempfile.TemporaryDirectory(prefix="nerune_stress_test_") as td2:
            td2_p = Path(td2)
            b2 = td2_p / "base"
            p2 = td2_p / "piped"
            save_tiny_chat_bundle(model, tok, b2)
            link_pipeline_to_bundle(
                b2,
                symbol="pipe::tiny_audit",
                triggers=["Q: unique_trigger_xyz?"],
                reply_text="OK",
                out_bundle_dir=p2,
                detector_layer=1,
                generator_layer=3,
                detector_threshold=0.985,
                detector_saturation_gap=0.01,
                bus_strength=80.0,
                consumer_threshold=0.85,
                chain_threshold=0.985,
                logit_boost=60.0,
                align_pool_multiple=16,
            )
            audit_rep = run_unlinked_stress_audit(b2, p2, max_new_tokens=4)
            self.assertEqual(audit_rep["hard_negatives_30"]["total_prompts"], 30)
            self.assertEqual(audit_rep["general_prompts_20"]["total_prompts"], 20)
            self.assertGreater(audit_rep["prose_perplexity_10"]["total_positions_checked"], 50)

            # 4. NABI Communication Map & Free Register Space smoke test
            from nabi_comm_map import analyze_bundle_nabi

            cmap_rep = analyze_bundle_nabi(b2, src_layer=1, run_ablations=True)
            self.assertEqual(cmap_rep["communication_map"]["n_layers"], 4)
            self.assertEqual(cmap_rep["communication_map"]["n_heads"], 3)
            self.assertGreater(cmap_rep["nabi_free_registers_transport"]["channels_below_isotropic"], 0)
            self.assertIn("nabi_free_registers", cmap_rep["bus_transport_comparison"])
            self.assertEqual(len(cmap_rep["causal_subspace_ablation"]["ablations"]), 4)

            # 5. BOS-Sink Persistent Bus Latching (L1 -> L2 Latch Head -> L3) + f64 KV-Cache parity!
            latch_manifest = {
                "schema": "nerune-skill-manifest-v1",
                "name": "tiny-latched-test",
                "manifest_version": "3.0.0",
                "align_pool_multiple": 16,
                "min_pool_lanes": 64,
                "min_detector_pool_lanes": 16,
                "persistent_latch": True,
                "latch_ratio": 1.05,
                "control_prompts": ["Q: unrelated weather\nA: "],
                "skills": [
                    {
                        "kind": "pipeline",
                        "symbol": "pipe::latch_a",
                        "detector_layer": 1,
                        "latch_layer": 2,
                        "generator_layer": 3,
                        "detector_threshold": 0.985,
                        "detector_saturation_gap": 0.01,
                        "bus_strength": 80.0,
                        "consumer_threshold": 0.88,
                        "chain_threshold": 0.985,
                        "eos_threshold": 0.985,
                        "logit_boost": 65.0,
                        "triggers": ["Q: latch_alpha? [1]"],
                        "reply": "OK1",
                    },
                    {
                        "kind": "pipeline",
                        "symbol": "pipe::latch_b",
                        "detector_layer": 1,
                        "latch_layer": 2,
                        "generator_layer": 3,
                        "detector_threshold": 0.985,
                        "detector_saturation_gap": 0.01,
                        "bus_strength": 80.0,
                        "consumer_threshold": 0.88,
                        "chain_threshold": 0.985,
                        "eos_threshold": 0.985,
                        "logit_boost": 65.0,
                        "triggers": ["Q: latch_beta? [2]"],
                        "reply": "OK2",
                    },
                ],
            }
            lm_path = td2_p / "latch_manifest.json"
            lm_path.write_text(json.dumps(latch_manifest, indent=2), encoding="utf-8")
            latch_out = td2_p / "latched_bundle"
            l_res = link_manifest_to_bundle(b2, lm_path, latch_out)
            self.assertEqual(l_res["layer_n_heads"], [3, 3, 4, 3])
            self.assertEqual(len(l_res["nabi_latch_heads"]), 1)
            self.assertTrue(l_res["all_post_batch_triggers_exact_match"])
            self.assertTrue(l_res["control_bit_exact_zero_vs_pool"])
            l_f64 = inspect_bundle(latch_out)
            self.assertTrue(l_f64["sha256_verified"])
            self.assertEqual(l_f64["model_config"]["layer_n_heads"], [3, 3, 4, 3])
            self.assertLessEqual(l_f64["kv_cache_parity"]["max_abs_logit_diff"], 1e-12)

            # 6. Multi-Turn NABI SR-Latch (L0 SET -> L1 Watch+Reset -> L2 SR-Latch -> L3 Gen) + f64 parity!
            srlatch_manifest = {
                "schema": "nerune-skill-manifest-v1",
                "name": "tiny-srlatch-test",
                "manifest_version": "4.0.0",
                "align_pool_multiple": 16,
                "min_pool_lanes": 64,
                "min_detector_pool_lanes": 16,
                "persistent_latch": True,
                "unlatch_on_turn": True,
                "latch_ratio": 1.05,
                "active_ratio": 1.05,
                "reset_threshold": 0.875,
                "control_prompts": ["user: unrelated weather\nassistant: "],
                "skills": [
                    {
                        "kind": "pipeline",
                        "symbol": "pipe::sr_a",
                        "detector_layer": 0,
                        "watch_layer": 1,
                        "latch_layer": 2,
                        "generator_layer": 3,
                        "detector_threshold": 0.985,
                        "detector_saturation_gap": 0.01,
                        "bus_strength": 80.0,
                        "consumer_threshold": 0.88,
                        "chain_threshold": 0.985,
                        "eos_threshold": 0.985,
                        "logit_boost": 65.0,
                        "triggers": ["user: sr_alpha? [1]\nassistant: "],
                        "reply": "OK1",
                    },
                    {
                        "kind": "pipeline",
                        "symbol": "pipe::sr_b",
                        "detector_layer": 0,
                        "watch_layer": 1,
                        "latch_layer": 2,
                        "generator_layer": 3,
                        "detector_threshold": 0.985,
                        "detector_saturation_gap": 0.01,
                        "bus_strength": 80.0,
                        "consumer_threshold": 0.88,
                        "chain_threshold": 0.985,
                        "eos_threshold": 0.985,
                        "logit_boost": 65.0,
                        "triggers": ["user: sr_beta? [2]\nassistant: "],
                        "reply": "OK2",
                    },
                ],
            }
            srm_path = td2_p / "srlatch_manifest.json"
            srm_path.write_text(json.dumps(srlatch_manifest, indent=2), encoding="utf-8")
            srlatch_out = td2_p / "srlatch_bundle"
            sr_res = link_manifest_to_bundle(b2, srm_path, srlatch_out)
            self.assertEqual(sr_res["layer_n_heads"], [3, 4, 4, 3])
            self.assertEqual(len(sr_res["nabi_latch_heads"]), 1)
            self.assertEqual(sr_res["nabi_latch_heads"][0]["mode"], "sr_latch_multiturn")
            self.assertEqual(sr_res["nabi_latch_heads"][0]["watch_layer"], 1)
            self.assertEqual(sr_res["nabi_latch_heads"][0]["latch_layer"], 2)
            self.assertEqual(len(sr_res["nabi_latch_heads"][0]["reset_lanes"]), 2)
            self.assertTrue(sr_res["all_post_batch_triggers_exact_match"])
            self.assertTrue(sr_res["control_bit_exact_zero_vs_pool"])
            sr_f64 = inspect_bundle(srlatch_out)
            self.assertTrue(sr_f64["sha256_verified"])
            self.assertEqual(sr_f64["model_config"]["layer_n_heads"], [3, 4, 4, 3])
            self.assertLessEqual(sr_f64["kv_cache_parity"]["max_abs_logit_diff"], 1e-12)

            # Validate 89M SR-Latch & Recency SR-Latch example manifest schemas
            sr89_path = REPO_ROOT / "examples" / "skills" / "nobunaga_89m_srlatch_manifest.json"
            self.assertTrue(sr89_path.exists())
            sr89 = json.loads(sr89_path.read_text(encoding="utf-8"))
            self.assertEqual(sr89["schema"], "nerune-skill-manifest-v1")
            self.assertTrue(sr89["persistent_latch"])
            self.assertTrue(sr89["unlatch_on_turn"])
            self.assertEqual(len(sr89["skills"]), 5)

            rec89_path = REPO_ROOT / "examples" / "skills" / "nobunaga_89m_recency_srlatch_manifest.json"
            self.assertTrue(rec89_path.exists())
            rec89 = json.loads(rec89_path.read_text(encoding="utf-8"))
            self.assertEqual(rec89["schema"], "nerune-skill-manifest-v1")
            self.assertTrue(rec89["persistent_latch"])
            self.assertTrue(rec89["unlatch_on_turn"])
            self.assertTrue(rec89["recency_clock"])
            self.assertEqual(len(rec89["skills"]), 5)

            # 7. 5-Stage Recency-Aware BOS-Clock SR-Latch (L0->L1->L2->L3->L4) + f64 parity
            #    AND multi-head payload sharding (> d_head skills on tiny d_head=8)!
            model5 = make_multilayer_causal_lm(
                vocab_size=tok.vocab_size,
                seq_len=64,
                d_model=24,
                n_heads=3,
                d_ff=32,
                n_layers=5,
                seed=777,
                reserve_dead_ffn_all_layers=True,
            )
            b5 = td2_p / "base5"
            save_tiny_chat_bundle(model5, tok, b5)
            rec_manifest = {
                "schema": "nerune-skill-manifest-v1",
                "name": "tiny-recency-srlatch-test",
                "manifest_version": "5.0.0",
                "align_pool_multiple": 16,
                "min_pool_lanes": 64,
                "min_detector_pool_lanes": 16,
                "persistent_latch": True,
                "unlatch_on_turn": True,
                "recency_clock": True,
                "latch_ratio": 1.4,
                "active_ratio": 0.9,
                "reset_threshold": 0.875,
                "clock_strength": 20.0,
                "control_prompts": ["user: unrelated weather\nassistant: "],
                "skills": [
                    {
                        "kind": "pipeline",
                        "symbol": "pipe::rec_a",
                        "detector_layer": 0,
                        "watch_layer": 1,
                        "clock_layer": 2,
                        "latch_layer": 3,
                        "generator_layer": 4,
                        "detector_threshold": 0.985,
                        "detector_saturation_gap": 0.01,
                        "bus_strength": 80.0,
                        "consumer_threshold": 0.86,
                        "chain_threshold": 0.985,
                        "eos_threshold": 0.985,
                        "logit_boost": 65.0,
                        "triggers": ["user: rec_alpha? [1]\nassistant: "],
                        "multiturn_triggers": ["user: rec_alpha?"],
                        "multiturn_detector_layer": 0,
                        "reply": "OK1",
                    },
                    {
                        "kind": "pipeline",
                        "symbol": "pipe::rec_b",
                        "detector_layer": 0,
                        "watch_layer": 1,
                        "clock_layer": 2,
                        "latch_layer": 3,
                        "generator_layer": 4,
                        "detector_threshold": 0.985,
                        "detector_saturation_gap": 0.01,
                        "bus_strength": 80.0,
                        "consumer_threshold": 0.86,
                        "chain_threshold": 0.985,
                        "eos_threshold": 0.985,
                        "logit_boost": 65.0,
                        "triggers": ["user: rec_beta? [2]\nassistant: "],
                        "multiturn_triggers": ["user: rec_beta?"],
                        "multiturn_detector_layer": 0,
                        "reply": "OK2",
                    },
                ],
            }
            rm_path = td2_p / "rec_manifest.json"
            rm_path.write_text(json.dumps(rec_manifest, indent=2), encoding="utf-8")
            rec_out = td2_p / "rec_bundle"
            r_res = link_manifest_to_bundle(b5, rm_path, rec_out)
            self.assertEqual(r_res["layer_n_heads"], [3, 4, 4, 4, 3])
            self.assertEqual(r_res["nabi_latch_heads"][0]["mode"], "recency_sr_latch_multiturn")
            self.assertEqual(len(r_res["nabi_latch_heads"][0]["reset_lanes"]), 2)
            self.assertEqual(len(r_res["nabi_latch_heads"][0]["active_gate_lanes"]), 2)
            self.assertEqual(len(r_res["nabi_latch_heads"][0]["clock_cancel_lanes"]), 2)
            self.assertTrue(r_res["all_post_batch_triggers_exact_match"])
            self.assertTrue(r_res["control_bit_exact_zero_vs_pool"])
            r_f64 = inspect_bundle(rec_out)
            self.assertTrue(r_f64["sha256_verified"])
            self.assertEqual(r_f64["model_config"]["layer_n_heads"], [3, 4, 4, 4, 3])
            self.assertLessEqual(r_f64["kv_cache_parity"]["max_abs_logit_diff"], 1e-12)

            # Multi-head sharding test: 9 skills > d_head=8 -> auto-allocates 2 Latch Heads on L2!
            shard_skills = [
                {
                    "kind": "pipeline",
                    "symbol": f"pipe::sh_{i}",
                    "detector_layer": 0,
                    "watch_layer": 1,
                    "latch_layer": 2,
                    "generator_layer": 3,
                    "detector_threshold": 0.99,
                    "detector_saturation_gap": 0.008,
                    "bus_strength": 80.0,
                    "consumer_threshold": 0.88,
                    "chain_threshold": 0.985,
                    "eos_threshold": 0.985,
                    "logit_boost": 65.0,
                    "triggers": [f"Q: shard_{i} end_{chr(65 + i) * 3}"],
                    "reply": f"R{i}",
                }
                for i in range(9)
            ]
            sh_manifest = {
                "schema": "nerune-skill-manifest-v1",
                "name": "tiny-shard-srlatch-test",
                "manifest_version": "4.0.0",
                "align_pool_multiple": 16,
                "min_pool_lanes": 96,
                "min_detector_pool_lanes": 32,
                "persistent_latch": True,
                "unlatch_on_turn": True,
                "control_prompts": ["user: unrelated weather\nassistant: "],
                "skills": shard_skills,
            }
            shm_path = td2_p / "sh_manifest.json"
            shm_path.write_text(json.dumps(sh_manifest, indent=2), encoding="utf-8")
            sh_out = td2_p / "sh_bundle"
            sh_res = link_manifest_to_bundle(b2, shm_path, sh_out)
            self.assertEqual(sh_res["layer_n_heads"], [3, 4, 5, 3])
            self.assertEqual(sh_res["nabi_latch_heads"][0]["n_latch_heads"], 2)
            self.assertTrue(sh_res["all_post_batch_triggers_exact_match"])
            self.assertTrue(sh_res["control_bit_exact_zero_vs_pool"])


if __name__ == "__main__":
    unittest.main()
