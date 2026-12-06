"""CLI entry point for inspecting, auditing, statically linking, and chatting with Nerune model bundles.

Pure NumPy (zero PyTorch dependency). Core implementation is split by responsibility into:
  - `bundle_runtime.py`: Bundle I/O, FastF32 KV-Cache engine, f32 bundle saving, local chat loop
  - `bundle_slot_pool.py`: Unused FFN slot pool discovery, expansion & cosine margin utilities
  - `bundle_latch_builder.py`: Low-reader-energy residual subspace & stateful attention latch builders
  - `bundle_skill_linker.py`: Static module linking, unlinking & declarative manifest batch linking
  - `bundle_audit.py`: Integrity inspection, shortcut audit, head scanning & linked-skill verification

All public and internal symbols remain re-exported from this module for backwards compatibility.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from bundle_audit import (  # noqa: E402, F401
    audit_bundle_ce12,
    inspect_bundle,
    list_linked_skills,
    scan_attention_heads,
    verify_linked_bundle,
)
from bundle_latch_builder import (  # noqa: E402, F401
    _compute_quiet_bus_basis,
    _install_nabi_bus_latch_head,
    _install_nabi_recency_sr_latch,
    _install_nabi_sr_latch_pair,
)
from bundle_runtime import (  # noqa: E402, F401
    FastF32CausalLM,
    FastF32Layer,
    _f32_forward_last_logits_and_layer_ln2,
    _f32_forward_last_logits_and_ln2,
    _save_f32_bundle,
    check_reserved_dead_lane,
    open_bundle_dir,
    run_chat,
)
from bundle_skill_linker import (  # noqa: E402, F401
    _check_skill_cross_isolation,
    _link_multi_prototype_phrase_inplace,
    _link_pipeline_inplace,
    link_manifest_to_bundle,
    link_phrase_to_bundle,
    link_pipeline_to_bundle,
    link_skill_to_bundle,
    patch_reserved_dead_lane,
    unlink_phrase_from_bundle,
    unlink_pipeline_from_bundle,
    unlink_skill_from_bundle,
)
from bundle_slot_pool import (  # noqa: E402, F401
    _append_reserved_dead_lane_all_layers,
    _collect_existing_keys_on_layer,
    _collect_used_lanes_by_layer,
    _ensure_free_lanes_on_layer,
    _expand_f32_dead_pool,
    _expand_f32_dead_pool_layer,
    _find_free_f32_dead_lanes,
    _find_free_final_dead_lanes,
    _spherical_max_safe_cosine,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nerune Local Bundle CLI (Inspect / Audit / Scan / Patch / Chat)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Verify SHA-256, reserved FFN slot, KV-Cache parity & fast-f32 diff")
    p_ins.add_argument("bundle", type=Path)

    p_aud = sub.add_parser("audit", help="Run unseen-entity memorization shortcut & attention audit")
    p_aud.add_argument("bundle", type=Path)

    p_scan = sub.add_parser("scan-heads", help="Rank all attention heads by prev-token, induction & BOS-sink roles")
    p_scan.add_argument("bundle", type=Path)

    p_cmap = sub.add_parser("comm-map", help="Extract inter-head coupling map, RW-PCA subspaces & low-reader-energy basis")
    p_cmap.add_argument("bundle", type=Path)
    p_cmap.add_argument("--src-layer", type=int, default=6)
    p_cmap.add_argument("--skip-ablations", action="store_true")

    p_pat = sub.add_parser("patch-dead-lane", help="Gradient-free rank-1 edit on reserved unused FFN slot")
    p_pat.add_argument("bundle", type=Path)
    p_pat.add_argument("--trigger-prompt", type=str, required=True)
    p_pat.add_argument("--target-text", type=str, required=True)
    p_pat.add_argument("--out-bundle", type=Path, required=True)
    p_pat.add_argument("--cosine-threshold", type=float, default=0.995)
    p_pat.add_argument("--logit-boost", type=float, default=40.0)

    p_link = sub.add_parser("link-skill", help="Link a single-token skill into a reserved unused FFN slot with spherical margin guard")
    p_link.add_argument("bundle", type=Path)
    p_link.add_argument("--symbol", type=str, required=True)
    p_link.add_argument("--trigger-prompt", type=str, required=True)
    p_link.add_argument("--target-text", type=str, required=True)
    p_link.add_argument("--out-bundle", type=Path, required=True)
    p_link.add_argument("--cosine-threshold", type=float, default=0.995)
    p_link.add_argument("--logit-boost", type=float, default=40.0)
    p_link.add_argument("--no-auto-reserve", action="store_true", help="Fail closed if no free FFN slot exists")

    p_unlink = sub.add_parser("unlink-skill", help="Unlink a skill and reclaim its reserved FFN slot")
    p_unlink.add_argument("bundle", type=Path)
    p_unlink.add_argument("--symbol", type=str, required=True)
    p_unlink.add_argument("--out-bundle", type=Path, required=True)

    p_list = sub.add_parser("list-skills", help="List linked modules and free reserved FFN slots in a bundle")
    p_list.add_argument("bundle", type=Path)

    p_lph = sub.add_parser("link-phrase", help="Link a multi-token phrase + <EOS> into reserved unused FFN slots")
    p_lph.add_argument("bundle", type=Path)
    p_lph.add_argument("--symbol", type=str, required=True)
    p_lph.add_argument("--trigger-prompt", type=str, required=True)
    p_lph.add_argument("--reply-text", type=str, required=True)
    p_lph.add_argument("--out-bundle", type=Path, required=True)
    p_lph.add_argument("--entry-threshold", type=float, default=0.995)
    p_lph.add_argument("--chain-threshold", type=float, default=0.995)
    p_lph.add_argument("--logit-boost", type=float, default=45.0)
    p_lph.add_argument("--align-pool", type=int, default=64)
    p_lph.add_argument("--relaxed-t68", action="store_true", help="Allow lower entry thresholds for paraphrase generalization")

    p_uph = sub.add_parser("unlink-phrase", help="Unlink a multi-token phrase and reclaim its reserved FFN slots")
    p_uph.add_argument("bundle", type=Path)
    p_uph.add_argument("--symbol", type=str, required=True)
    p_uph.add_argument("--out-bundle", type=Path, required=True)

    p_lpp = sub.add_parser("link-pipeline", help="Link a 2-stage cross-layer serial pipeline (detector layer -> residual bus -> generator layer)")
    p_lpp.add_argument("bundle", type=Path)
    p_lpp.add_argument("--symbol", type=str, required=True)
    p_lpp.add_argument("--trigger-prompt", type=str, action="append", required=True, help="Trigger prompt (repeatable for multi-prototype intent detection)")
    p_lpp.add_argument("--reply-text", type=str, required=True)
    p_lpp.add_argument("--out-bundle", type=Path, required=True)
    p_lpp.add_argument("--detector-layer", type=int, default=6)
    p_lpp.add_argument("--generator-layer", type=int, default=None)
    p_lpp.add_argument("--detector-threshold", type=float, default=0.90)
    p_lpp.add_argument("--detector-sat-gap", type=float, default=0.04)
    p_lpp.add_argument("--bus-strength", type=float, default=100.0)
    p_lpp.add_argument("--consumer-threshold", type=float, default=0.65)
    p_lpp.add_argument("--chain-threshold", type=float, default=0.88)
    p_lpp.add_argument("--logit-boost", type=float, default=70.0)
    p_lpp.add_argument("--align-pool", type=int, default=64)
    p_lpp.add_argument("--strict-t68", action="store_true")

    p_upp = sub.add_parser("unlink-pipeline", help="Unlink a cross-layer serial pipeline and reclaim both detector and generator slots")
    p_upp.add_argument("bundle", type=Path)
    p_upp.add_argument("--symbol", type=str, required=True)
    p_upp.add_argument("--out-bundle", type=Path, required=True)

    p_lm = sub.add_parser("link-manifest", help="Batch-link a declarative skill manifest JSON with conflict & control verification")
    p_lm.add_argument("bundle", type=Path)
    p_lm.add_argument("--manifest", type=Path, required=True)
    p_lm.add_argument("--out-bundle", type=Path, required=True)
    p_lm.add_argument("--min-pool-lanes", type=int, default=None)

    p_ver = sub.add_parser("verify-skills", help="Reload and verify linked modules, detector causal ablation, paraphrases & control prompts")
    p_ver.add_argument("bundle", type=Path)
    p_ver.add_argument("--base-bundle", type=Path, default=None)
    p_ver.add_argument("--manifest", type=Path, default=None)

    p_chat = sub.add_parser("chat", help="Run one-shot or interactive local chat")
    p_chat.add_argument("bundle", type=Path)
    p_chat.add_argument("--prompt", type=str, default=None)
    p_chat.add_argument("--max-new-tokens", type=int, default=64)
    p_chat.add_argument("--strategy", choices=("greedy", "temperature", "top_k", "top_p"), default="greedy")
    p_chat.add_argument("--temperature", type=float, default=0.8)
    p_chat.add_argument("--top-k", type=int, default=None)
    p_chat.add_argument("--top-p", type=float, default=None)
    p_chat.add_argument("--seed", type=int, default=42)
    p_chat.add_argument("--fast-f32", action="store_true", help="Use fast float32 KV-Cache engine (recommended for 45M/125M)")
    p_chat.add_argument("--stream", action="store_true", help="Stream decoded UTF-8 tokens live")

    p_ui = sub.add_parser("serve-ui", help="Start the local interactive browser chat & internal diagnostics UI")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--models-dir", type=Path, default=None)
    p_ui.add_argument("--bundle", type=Path, action="append", default=[])
    p_ui.add_argument("--max-loaded", type=int, default=2)
    p_ui.add_argument("--open", action="store_true")

    args = parser.parse_args()
    if args.cmd == "inspect":
        print(json.dumps(inspect_bundle(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "audit":
        print(json.dumps(audit_bundle_ce12(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "scan-heads":
        print(json.dumps(scan_attention_heads(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "comm-map":
        from nabi_comm_map import analyze_bundle_nabi

        res = analyze_bundle_nabi(
            args.bundle,
            src_layer=args.src_layer,
            run_ablations=(not args.skip_ablations),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "patch-dead-lane":
        res = patch_reserved_dead_lane(
            args.bundle,
            trigger_prompt=args.trigger_prompt,
            target_text=args.target_text,
            out_bundle_dir=args.out_bundle,
            cosine_threshold=args.cosine_threshold,
            logit_boost=args.logit_boost,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "link-skill":
        res = link_skill_to_bundle(
            args.bundle,
            symbol=args.symbol,
            trigger_prompt=args.trigger_prompt,
            target_text=args.target_text,
            out_bundle_dir=args.out_bundle,
            cosine_threshold=args.cosine_threshold,
            logit_boost=args.logit_boost,
            auto_reserve_lane=(not args.no_auto_reserve),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "unlink-skill":
        res = unlink_skill_from_bundle(
            args.bundle,
            symbol=args.symbol,
            out_bundle_dir=args.out_bundle,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "list-skills":
        print(json.dumps(list_linked_skills(args.bundle), indent=2, ensure_ascii=False))
    elif args.cmd == "link-phrase":
        res = link_phrase_to_bundle(
            args.bundle,
            symbol=args.symbol,
            trigger_prompt=args.trigger_prompt,
            reply_text=args.reply_text,
            out_bundle_dir=args.out_bundle,
            entry_threshold=args.entry_threshold,
            chain_threshold=args.chain_threshold,
            logit_boost=args.logit_boost,
            align_pool_multiple=args.align_pool,
            strict_t68=(not args.relaxed_t68),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "unlink-phrase":
        res = unlink_phrase_from_bundle(
            args.bundle,
            symbol=args.symbol,
            out_bundle_dir=args.out_bundle,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "link-pipeline":
        res = link_pipeline_to_bundle(
            args.bundle,
            symbol=args.symbol,
            triggers=args.trigger_prompt,
            reply_text=args.reply_text,
            out_bundle_dir=args.out_bundle,
            detector_layer=args.detector_layer,
            generator_layer=args.generator_layer,
            detector_threshold=args.detector_threshold,
            detector_saturation_gap=args.detector_sat_gap,
            bus_strength=args.bus_strength,
            consumer_threshold=args.consumer_threshold,
            chain_threshold=args.chain_threshold,
            logit_boost=args.logit_boost,
            align_pool_multiple=args.align_pool,
            strict_t68=args.strict_t68,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "unlink-pipeline":
        res = unlink_pipeline_from_bundle(
            args.bundle,
            symbol=args.symbol,
            out_bundle_dir=args.out_bundle,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "link-manifest":
        res = link_manifest_to_bundle(
            args.bundle,
            manifest_path=args.manifest,
            out_bundle_dir=args.out_bundle,
            min_pool_lanes_override=args.min_pool_lanes,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "verify-skills":
        res = verify_linked_bundle(
            args.bundle,
            base_bundle_path=args.base_bundle,
            manifest_path=args.manifest,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "chat":
        out = run_chat(
            args.bundle,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            strategy=args.strategy,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
            fast_f32=args.fast_f32,
            stream=args.stream,
        )
        if out is not None and not args.stream:
            print(json.dumps(out, indent=2, ensure_ascii=False))
    elif args.cmd == "serve-ui":
        from nerune_chat_ui import serve_chat_ui

        serve_chat_ui(
            host=args.host,
            port=args.port,
            models_dir=args.models_dir,
            extra_bundles=args.bundle,
            max_loaded_models=args.max_loaded,
            open_browser=args.open,
        )


if __name__ == "__main__":
    raise SystemExit(main())
