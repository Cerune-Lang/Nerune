"""Unified CLI and lightweight Browser A/B Verification UI for Nerune Circuit Overlays
(`nerune-circuit-overlay-v1`) across BOTH GPT-2 Small and Nerune 89M.

Commands:
  build-nobunaga                 Compile & save both Nerune-GPT2-Small-nobunaga and Nerune-89M-nobunaga-common-ir
  build-blind-hybrid             End-to-end label-free discovery -> S2 IR -> read-only saved overlay (GPT-2 / Qwen2.5)
  build-blind-h10                End-to-end repetition-free H10 multi-hop bridge discovery -> S2 IR -> saved overlay
  verify <overlay_dir>           Verify SHA-256 bindings, (E, I, B), unlink recovery, and causal ablation from disk
  compare <overlay_dir>          Compare Base vs Patched on presets or a custom prompt
  chat <overlay_dir>             Interactive Base vs Patched REPL
  serve [--port 8766]            Launch local Browser A/B UI switching between GPT-2 Small and Nerune 89M overlays
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from overlay_bundle import (  # noqa: E402
    compare_base_vs_patched_prompt,
    compile_and_save_overlay_bundle,
    load_overlay_bundle,
    verify_overlay_in_memory,
)

DEFAULT_MANIFESTS_PATH = THIS_DIR / "nobunaga_cross_model_manifests.json"
DEFAULT_GPT2_BASE = REPO_ROOT / "artifacts" / "models" / "gpt2-small"
DEFAULT_NERUNE_BASE = REPO_ROOT / "artifacts" / "models" / "Nerune-89M-JA-Multi-Turn-v0.1.0"
DEFAULT_QWEN_BASE = REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b"
DEFAULT_GPT2_OUT = REPO_ROOT / "artifacts" / "models" / "Nerune-GPT2-Small-nobunaga"
DEFAULT_NERUNE_OUT = REPO_ROOT / "artifacts" / "models" / "Nerune-89M-nobunaga-common-ir"
DEFAULT_QWEN_OUT = REPO_ROOT / "artifacts" / "models" / "Nerune-Qwen2.5-0.5B-nobunaga"
DEFAULT_GPT2_BLIND_OUT = REPO_ROOT / "artifacts" / "models" / "Nerune-GPT2-Small-blind-hybrid"
DEFAULT_QWEN_BLIND_OUT = REPO_ROOT / "artifacts" / "models" / "Nerune-Qwen2.5-0.5B-blind-hybrid"
DEFAULT_GPT2_H10_OUT = REPO_ROOT / "artifacts" / "models" / "Nerune-GPT2-Small-h10-bridge"
DEFAULT_QWEN_H10_OUT = REPO_ROOT / "artifacts" / "models" / "Nerune-Qwen2.5-0.5B-h10-bridge"


def cmd_build_blind_hybrid(args: argparse.Namespace) -> int:
    from blind_semantic_compiler import compile_blind_hybrid_overlay_for_target

    targets = []
    if args.only in ("all", "gpt2"):
        targets.append(("gpt2_small", Path(args.gpt2_base), Path(args.gpt2_out)))
    if args.only in ("all", "qwen25"):
        targets.append(("qwen2.5_0.5b", Path(args.qwen_base), Path(args.qwen_out)))

    results: dict[str, Any] = {}
    all_ok = True
    for fam, base_dir, out_dir in targets:
        res = compile_blind_hybrid_overlay_for_target(
            target_family=fam,
            base_model_dir=base_dir,
            out_overlay_dir=out_dir,
            branch0_token=args.branch0_token,
            branch1_token=args.branch1_token,
        )
        s3 = res["stage3_compiled_overlay_bundle"]
        s4 = res["stage4_disk_reload_closed_loop_audit"]
        ok = bool(
            s3["neir_v2_verified"]
            and s3["s2_discovered_contract_verified"]
            and s3["s2_composition_contract_verified"]
            and s4["disk_reload_sha256_verified"]
            and s4["read_only_base_weights_verified"]
            and s4["reversible_unlink_max_abs_diff"] == 0.0
            and s4["causal_ablation_max_abs_diff"] == 0.0
        )
        all_ok = all_ok and ok
        results[fam] = {
            "overlay_dir": res["overlay_dir"],
            "ok": ok,
            "discovered_site": f"L{res['stage1_and_1b_blind_discovery']['discovered_layer']} {res['stage1_and_1b_blind_discovery']['discovered_role']}",
            "z_hat_purity": round(res["stage2_blind_1d_switch_and_partition"]["unsealed_z_hat_purity_acc"], 4),
            "unseen_clean_pair": round(s4["unseen_6th_template_clean_pair_acc"], 4),
            "unseen_clean_top1": round(s4["unseen_6th_template_clean_top1_acc"], 4),
            "closed_loop_blind_steer_pair": round(s4["closed_loop_blind_upstream_steering"]["hybrid_iia_pair"], 4),
            "closed_loop_rand_steer_pair": round(s4["closed_loop_random_upstream_control"]["hybrid_iia_pair"], 4),
            "inv_I_flips": s4["invariance_I_top1_flips"],
            "ood_delta_ppl": round(s4["ood_prose_delta_ppl"], 5),
        }
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if all_ok else 1


def cmd_build_blind_h10(args: argparse.Namespace) -> int:
    from blind_multihop_compiler import compile_blind_multihop_overlay_for_target

    targets = []
    if args.only in ("all", "gpt2"):
        targets.append(("gpt2_small", Path(args.gpt2_base), Path(args.gpt2_out)))
    if args.only in ("all", "qwen25"):
        targets.append(("qwen2.5_0.5b", Path(args.qwen_base), Path(args.qwen_out)))

    results: dict[str, Any] = {}
    all_ok = True
    for fam, base_dir, out_dir in targets:
        res = compile_blind_multihop_overlay_for_target(
            target_family=fam,
            base_model_dir=base_dir,
            out_overlay_dir=out_dir,
        )
        s2 = res["stage2_blind_equivalence_and_bridge"]
        s3 = res["stage3_compiled_overlay_bundle"]
        s4 = res["stage4_disk_reload_closed_loop_audit"]
        cl = s4["closed_loop_cross_hop_bridge_steering"]
        ok = bool(
            s3["neir_v2_verified"]
            and s3["s2_discovered_contract_verified"]
            and s3["s2_composition_contract_verified"]
            and s4["disk_reload_sha256_verified"]
            and s4["read_only_base_weights_verified"]
            and s4["reversible_unlink_max_abs_diff"] == 0.0
            and s4["causal_ablation_max_abs_diff"] == 0.0
        )
        all_ok = all_ok and ok
        results[fam] = {
            "overlay_dir": res["overlay_dir"],
            "ok": ok,
            "bridge_site": f"L{s2['discovered_bridge_layer']} {res['stage1_blind_localization']['discovered_role']}",
            "n_clusters": s2["n_blind_clusters"],
            "ARI": round(s2["unsealed_adjusted_rand_index"], 4),
            "var_kind": s3["auto_classified_variable_kind"],
            "train_24_top1": round(s4["train_24_mixed_multihop_clean_top1_acc"], 4),
            "unseen_5th_curr_top1": round(s4["unseen_5th_template_curr_clean_top1_acc"], 4),
            "unseen_6th_lang_top1": round(s4["unseen_6th_template_lang_clean_top1_acc"], 4),
            "steer_full_top1": round(cl["full_bridge_top1_acc"], 4),
            "steer_rand_top1": round(cl["random_vector_top1_acc"], 4),
            "steer_low_idf_top1": round(cl["wrong_site_low_idf_top1_acc"], 4),
            "inv_I_flips": s4["invariance_I_top1_flips"],
            "ood_delta_ppl": round(s4["ood_prose_delta_ppl"], 5),
        }
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if all_ok else 1


def cmd_build_nobunaga(args: argparse.Namespace) -> int:
    cfg = json.loads(Path(args.manifests).read_text(encoding="utf-8"))
    targets = []
    if args.only in ("all", "gpt2"):
        targets.append(("gpt2_small_nobunaga", Path(args.gpt2_base), Path(args.gpt2_out)))
    if args.only in ("all", "89m"):
        targets.append(("nerune_89m_nobunaga", Path(args.nerune_base), Path(args.nerune_out)))
    if args.only in ("all", "qwen25"):
        targets.append(("qwen25_0_5b_nobunaga", Path(args.qwen_base), Path(args.qwen_out)))

    results: dict[str, Any] = {}
    for key, base_dir, out_dir in targets:
        manifest = compile_and_save_overlay_bundle(cfg[key], base_dir, out_dir)
        bv = manifest["build_verification"]
        results[manifest["name"]] = {
            "out_dir": str(out_dir),
            "passed": bv["passed"],
            "added_ffn_units": manifest["added_ffn_units"],
            "added_params": manifest["added_params"],
            "added_param_ratio_pct": round(manifest["added_param_ratio_pct"], 5),
            "all_skills_hit": bv["all_skills_hit"],
            "I_flips": bv["invariance_I"]["top1_flips"],
            "I_max_diff": round(bv["invariance_I"]["max_abs_logit_diff"], 6),
            "delta_ppl": round(bv["invariance_I"]["prose_delta_ppl"], 6),
            "B_flips": bv["boundary_B"]["top1_flips"],
            "B_max_diff": round(bv["boundary_B"]["max_abs_logit_diff"], 6),
            "unlink_diff": bv["reversible_unlink_max_abs_diff"],
            "ablation_diff": bv["causal_ablation_max_abs_diff"],
            "neir_v2_diff": bv["neir_v2_bridge_max_abs_diff"],
            "build_sec": round(manifest["build_runtime_seconds"], 2),
        }
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0 if all(v["passed"] for v in results.values()) else 1


def cmd_verify(args: argparse.Namespace) -> int:
    odir = Path(args.overlay_dir)
    adapter, extra_ffn, manifest = load_overlay_bundle(odir, repo_root=REPO_ROOT)
    neir_doc = json.loads((odir / manifest["files"]["neir_v2_circuit"]["path"]).read_text(encoding="utf-8"))
    ver = verify_overlay_in_memory(
        adapter=adapter,
        extra_ffn=extra_ffn,
        layer_idx=int(manifest["added_layers"][0]),
        skills_meta=manifest["skills"],
        inv_prompts=manifest["invariance_prompts"],
        inv_prose=manifest["invariance_prose_passages"],
        bnd_prompts=manifest["boundary_hard_negatives"],
        max_delta_ppl=float(manifest["max_delta_ppl"]),
        neir_doc=neir_doc,
    )
    out = {
        "name": manifest["name"],
        "target_family": manifest["target_family"],
        "sha256_all_verified": True,
        "read_only_base_weights": ver["read_only_base_weights_verified"],
        "passed": ver["passed"],
        "skills": ver["skills"],
        "invariance_I": ver["invariance_I"],
        "boundary_B": ver["boundary_B"],
        "reversible_unlink_max_abs_diff": ver["reversible_unlink_max_abs_diff"],
        "causal_ablation_max_abs_diff": ver["causal_ablation_max_abs_diff"],
        "neir_v2_bridge_max_abs_diff": ver["neir_v2_bridge_max_abs_diff"],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if ver["passed"] else 1


def cmd_compare(args: argparse.Namespace) -> int:
    odir = Path(args.overlay_dir)
    adapter, extra_ffn, manifest = load_overlay_bundle(odir, repo_root=REPO_ROOT)
    prompts: list[tuple[str, str]] = []
    if args.prompt:
        prompts.append(("custom", args.prompt))
    else:
        for sk in manifest["skills"]:
            prompts.append((f"trigger:{sk['symbol']}", sk["trigger"]))
        for p in manifest["boundary_hard_negatives"][:2]:
            prompts.append(("boundary_B", p))
        for p in manifest["invariance_prompts"][:2]:
            prompts.append(("invariance_I", p))

    rows = []
    for tag, p in prompts:
        res = compare_base_vs_patched_prompt(adapter, extra_ffn, p, max_new_tokens=args.max_new_tokens)
        res["category"] = tag
        rows.append(res)
    print(json.dumps({"bundle": manifest["name"], "comparisons": rows}, indent=2, ensure_ascii=False))
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    odir = Path(args.overlay_dir)
    adapter, extra_ffn, manifest = load_overlay_bundle(odir, repo_root=REPO_ROOT)
    is_ja_chat = manifest["target_family"] == "nerune_89m"
    print(f"Loaded `{manifest['name']}` ({manifest['target_family']}, +{manifest['added_ffn_units']} FFN units)")
    print("Base weights are read-only. Type a prompt (or `quit` to exit).")
    if is_ja_chat:
        print("Tip: raw text is auto-wrapped as `user: <text>\\nassistant: ` unless `user:` is already present.")
    else:
        print("Tip: try `Question: Who was Oda Nobunaga?` (auto-adds `\\nAnswer:` if `Question:` lacks it).")
    while True:
        try:
            raw = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw or raw.lower() in ("quit", "exit", ":q"):
            break
        prompt = raw
        if is_ja_chat and "user:" not in raw and "assistant:" not in raw:
            prompt = f"user: {raw}\nassistant: "
        elif (not is_ja_chat) and raw.startswith("Question:") and "Answer:" not in raw:
            prompt = f"{raw}\nAnswer:"
        res = compare_base_vs_patched_prompt(adapter, extra_ffn, prompt, max_new_tokens=args.max_new_tokens)
        print(f"  [Base   ] {res['base_text']!r}")
        print(f"  [Patched] {res['patched_text']!r}")
        print(
            f"  [Stats  ] fired={res['circuit_fired']} | max_logit_diff={res['first_step_max_abs_logit_diff']:.6f} "
            f"| max_act={res['first_step_max_extra_unit_activation']:.4f} | {res['generation_ms']:.0f} ms"
        )
    return 0


_UI_HTML = """<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8"/>
<title>Nerune Overlay A/B Verification UI (GPT-2 Small &amp; Nerune 89M)</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
  header { padding: 14px 20px; background: #1e293b; border-bottom: 1px solid #334155; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
  h1 { font-size: 16px; margin: 0; }
  select, button, textarea, input { font: inherit; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; padding: 6px 10px; }
  button { background: #2563eb; border-color: #3b82f6; cursor: pointer; }
  button:hover { background: #1d4ed8; }
  button.preset { background: #1e293b; border-color: #475569; font-size: 12px; text-align: left; }
  button.preset:hover { background: #334155; }
  main { max-width: 1100px; margin: 18px auto; padding: 0 18px; display: grid; gap: 16px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 14px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre-wrap; background: #0b1220; padding: 10px; border-radius: 6px; border: 1px solid #334155; min-height: 54px; }
  .meta { font-size: 12px; color: #94a3b8; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; background: #334155; margin-right: 6px; }
  .fired { background: #065f46; color: #d1fae5; }
  .idle { background: #334155; color: #cbd5e1; }
</style>
</head>
<body>
<header>
  <h1>Nerune Overlay A/B Verifier</h1>
  <label>Model:
    <select id="bundleSel"></select>
  </label>
  <label>Max tokens:
    <input id="maxTok" type="number" value="14" min="1" max="40" style="width:60px"/>
  </label>
  <span id="bundleMeta" class="meta"></span>
</header>
<main>
  <div class="card">
    <div class="meta">Presets (Trigger E / Boundary Hard Negative B / Invariance Control I):</div>
    <div id="presetBar" class="presets"></div>
    <div style="margin-top:12px; display:flex; gap:10px;">
      <textarea id="promptBox" rows="2" style="flex:1;" placeholder="Enter prompt..."></textarea>
      <button id="runBtn">Compare Base vs Patched</button>
    </div>
  </div>
  <div class="grid2">
    <div class="card">
      <div style="margin-bottom:8px;"><strong>Base Model (Read-Only Untouched)</strong></div>
      <div id="baseOut" class="mono"></div>
    </div>
    <div class="card">
      <div style="margin-bottom:8px;"><strong>Patched Overlay (Common Semantic IR)</strong> <span id="fireBadge" class="badge idle">idle</span></div>
      <div id="patchedOut" class="mono"></div>
    </div>
  </div>
  <div class="card">
    <div id="statsOut" class="meta">Ready.</div>
  </div>
</main>
<script>
let BUNDLES = {};
async function init() {
  const res = await fetch('/api/bundles');
  BUNDLES = await res.json();
  const sel = document.getElementById('bundleSel');
  sel.innerHTML = '';
  for (const [k, v] of Object.entries(BUNDLES)) {
    const opt = document.createElement('option');
    opt.value = k;
    opt.textContent = v.name + ' (' + v.target_family + ', +' + v.added_ffn_units + ' units)';
    sel.appendChild(opt);
  }
  sel.onchange = renderSelected;
  renderSelected();
}
function renderSelected() {
  const k = document.getElementById('bundleSel').value;
  const b = BUNDLES[k];
  if (!b) return;
  document.getElementById('bundleMeta').textContent =
    `act=${b.activation_kind} | +${b.added_params} params (+${b.added_param_ratio_pct.toFixed(4)}%) | ΔPPL=${b.prose_delta_ppl.toFixed(5)}`;
  const bar = document.getElementById('presetBar');
  bar.innerHTML = '';
  for (const p of b.presets) {
    const btn = document.createElement('button');
    btn.className = 'preset';
    btn.textContent = `[${p.tag}] ${p.label}`;
    btn.onclick = () => { document.getElementById('promptBox').value = p.prompt; runCompare(); };
    bar.appendChild(btn);
  }
  if (b.presets.length) document.getElementById('promptBox').value = b.presets[0].prompt;
}
async function runCompare() {
  const bundle = document.getElementById('bundleSel').value;
  const prompt = document.getElementById('promptBox').value;
  const max_new_tokens = parseInt(document.getElementById('maxTok').value || '14', 10);
  document.getElementById('statsOut').textContent = 'Running Base vs Patched on CPU...';
  const res = await fetch('/api/compare', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({bundle, prompt, max_new_tokens})
  });
  const data = await res.json();
  if (data.error) { document.getElementById('statsOut').textContent = 'Error: ' + data.error; return; }
  document.getElementById('baseOut').textContent = data.base_text;
  document.getElementById('patchedOut').textContent = data.patched_text;
  const fb = document.getElementById('fireBadge');
  fb.textContent = data.circuit_fired ? 'CIRCUIT FIRED' : 'INACTIVE (0)';
  fb.className = 'badge ' + (data.circuit_fired ? 'fired' : 'idle');
  document.getElementById('statsOut').textContent =
    `max_abs_logit_diff=${data.first_step_max_abs_logit_diff.toFixed(6)} | max_extra_act=${data.first_step_max_extra_unit_activation.toFixed(5)} | changed=${data.output_changed} | ${data.generation_ms.toFixed(0)} ms`;
}
document.getElementById('runBtn').onclick = runCompare;
init();
</script>
</body>
</html>
"""


def cmd_serve(args: argparse.Namespace) -> int:
    candidates = [
        ("gpt2", Path(args.gpt2_overlay)),
        ("89m", Path(args.nerune_overlay)),
        ("qwen25", Path(args.qwen_overlay)),
    ]
    loaded: dict[str, tuple[Any, Any, dict[str, Any]]] = {}
    meta_api: dict[str, Any] = {}
    for key, odir in candidates:
        if (odir / "overlay_manifest.json").exists():
            adapter, extra_ffn, manifest = load_overlay_bundle(odir, repo_root=REPO_ROOT)
            loaded[key] = (adapter, extra_ffn, manifest)
            presets = []
            for sk in manifest["skills"]:
                presets.append({"tag": "E", "label": sk["symbol"], "prompt": sk["trigger"]})
            for p in manifest["boundary_hard_negatives"][:3]:
                presets.append({"tag": "B", "label": p.splitlines()[0][:32], "prompt": p})
            for p in manifest["invariance_prompts"][:2]:
                presets.append({"tag": "I", "label": p.splitlines()[0][:32], "prompt": p})
            meta_api[key] = {
                "name": manifest["name"],
                "target_family": manifest["target_family"],
                "activation_kind": manifest["activation_kind"],
                "added_ffn_units": manifest["added_ffn_units"],
                "added_params": manifest["added_params"],
                "added_param_ratio_pct": manifest["added_param_ratio_pct"],
                "prose_delta_ppl": manifest["build_verification"]["invariance_I"]["prose_delta_ppl"],
                "presets": presets,
            }
    if not loaded:
        print("No saved overlay bundles found. Run `build-nobunaga` first.", file=sys.stderr)
        return 1

    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                body = _UI_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/bundles":
                self._send_json(meta_api)
            else:
                self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:
            if self.path != "/api/compare":
                self._send_json({"error": "not found"}, status=404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            bkey = req.get("bundle")
            if bkey not in loaded:
                self._send_json({"error": f"unknown bundle `{bkey}`"}, status=400)
                return
            adapter, extra_ffn, _ = loaded[bkey]
            with lock:
                res = compare_base_vs_patched_prompt(
                    adapter,
                    extra_ffn,
                    str(req.get("prompt", "")),
                    max_new_tokens=max(1, min(int(req.get("max_new_tokens", 14)), 40)),
                )
            self._send_json(res)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Serving Nerune Overlay A/B UI at http://{args.host}:{args.port} (loaded: {list(loaded.keys())})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Nerune Common Semantic IR Overlay CLI & A/B UI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-nobunaga", help="Build & verify GPT-2 Small, 89M, and Qwen2.5-0.5B overlays")
    p_build.add_argument("--manifests", default=str(DEFAULT_MANIFESTS_PATH))
    p_build.add_argument("--only", choices=("all", "gpt2", "89m", "qwen25"), default="all")
    p_build.add_argument("--gpt2-base", default=str(DEFAULT_GPT2_BASE))
    p_build.add_argument("--nerune-base", default=str(DEFAULT_NERUNE_BASE))
    p_build.add_argument("--qwen-base", default=str(DEFAULT_QWEN_BASE))
    p_build.add_argument("--gpt2-out", default=str(DEFAULT_GPT2_OUT))
    p_build.add_argument("--nerune-out", default=str(DEFAULT_NERUNE_OUT))
    p_build.add_argument("--qwen-out", default=str(DEFAULT_QWEN_OUT))
    p_build.set_defaults(func=cmd_build_nobunaga)

    p_blind = sub.add_parser(
        "build-blind-hybrid",
        help="Run closed-loop label-free discovery -> S2 IR -> read-only saved overlay (GPT-2 / Qwen2.5)",
    )
    p_blind.add_argument("--only", choices=("all", "gpt2", "qwen25"), default="all")
    p_blind.add_argument("--gpt2-base", default=str(DEFAULT_GPT2_BASE))
    p_blind.add_argument("--qwen-base", default=str(DEFAULT_QWEN_BASE))
    p_blind.add_argument("--gpt2-out", default=str(DEFAULT_GPT2_BLIND_OUT))
    p_blind.add_argument("--qwen-out", default=str(DEFAULT_QWEN_BLIND_OUT))
    p_blind.add_argument("--branch0-token", default=" alpha")
    p_blind.add_argument("--branch1-token", default=" beta")
    p_blind.set_defaults(func=cmd_build_blind_hybrid)

    p_h10 = sub.add_parser(
        "build-blind-h10",
        help="Run repetition-free H10 multi-hop bridge discovery -> S2 IR -> read-only saved overlay (GPT-2 / Qwen2.5)",
    )
    p_h10.add_argument("--only", choices=("all", "gpt2", "qwen25"), default="all")
    p_h10.add_argument("--gpt2-base", default=str(DEFAULT_GPT2_BASE))
    p_h10.add_argument("--qwen-base", default=str(DEFAULT_QWEN_BASE))
    p_h10.add_argument("--gpt2-out", default=str(DEFAULT_GPT2_H10_OUT))
    p_h10.add_argument("--qwen-out", default=str(DEFAULT_QWEN_H10_OUT))
    p_h10.set_defaults(func=cmd_build_blind_h10)

    p_ver = sub.add_parser("verify", help="Verify saved overlay bundle from disk")
    p_ver.add_argument("overlay_dir")
    p_ver.set_defaults(func=cmd_verify)

    p_cmp = sub.add_parser("compare", help="Compare Base vs Patched on presets or custom prompt")
    p_cmp.add_argument("overlay_dir")
    p_cmp.add_argument("--prompt", default=None)
    p_cmp.add_argument("--max-new-tokens", type=int, default=14)
    p_cmp.set_defaults(func=cmd_compare)

    p_chat = sub.add_parser("chat", help="Interactive Base vs Patched REPL")
    p_chat.add_argument("overlay_dir")
    p_chat.add_argument("--max-new-tokens", type=int, default=14)
    p_chat.set_defaults(func=cmd_chat)

    p_srv = sub.add_parser("serve", help="Start local Browser A/B UI")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8766)
    p_srv.add_argument("--gpt2-overlay", default=str(DEFAULT_GPT2_OUT))
    p_srv.add_argument("--nerune-overlay", default=str(DEFAULT_NERUNE_OUT))
    p_srv.add_argument("--qwen-overlay", default=str(DEFAULT_QWEN_OUT))
    p_srv.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
