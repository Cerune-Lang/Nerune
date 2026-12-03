"""Nerune Interactive Chat & Live NABI X-Ray Diagnostics Web UI.

Zero-dependency (Python stdlib + NumPy) local web UI for testing `nerune-tiny-chat-bundle-v1`
bundles interactively with:
  - Multi-turn & single-turn chat with live SSE token streaming
  - Side-by-side A/B model comparison (e.g., Base 89M vs Linked NABI SR-Latch / Recency)
  - Live NABI X-Ray telemetry (BOS-Sink Latch / Watch / Clock attention weights, per-role
    dead-lane activations, fired skill symbols, and SHA-256 verification status)
  - 1-click semantic, Hard Negative, and multi-turn reset/re-latch preset tests

Usage (Windows PowerShell):
    experiments\\model_semantic_ir\\.venv\\Scripts\\python.exe experiments\\model_semantic_ir\\nerune_chat_ui.py --port 8765
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable
import urllib.parse
import webbrowser
import zipfile

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nerune_bundle_cli import FastF32CausalLM, open_bundle_dir
from phase11a_tokenizer import EOS_ID
from phase11d_tiny_chat import ParkMillerRng, select_next_token


# ---------------------------------------------------------------------------
# Bundle Discovery & Fast Metadata Inspection
# ---------------------------------------------------------------------------


def _read_manifest_only(bundle_path: Path) -> dict[str, Any] | None:
    try:
        if bundle_path.is_dir():
            mp = bundle_path / "manifest.json"
            if not mp.exists():
                return None
            raw = mp.read_text(encoding="utf-8")
        elif bundle_path.is_file() and bundle_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(bundle_path, "r") as zf:
                names = set(zf.namelist())
                if "manifest.json" not in names:
                    return None
                raw = zf.read("manifest.json").decode("utf-8")
        else:
            return None
        doc = json.loads(raw)
        if doc.get("schema") != "nerune-tiny-chat-bundle-v1":
            return None
        return doc
    except Exception:
        return None


def summarize_bundle_manifest(bundle_id: str, bundle_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    cfg = manifest["model_config"]
    n_layers = int(cfg["n_layers"])
    base_heads = int(cfg["n_heads"])
    layer_d_ff = [int(x) for x in cfg.get("layer_d_ff", [int(cfg["d_ff"])] * n_layers)]
    layer_n_heads = [int(x) for x in cfg.get("layer_n_heads", [base_heads] * n_layers)]
    extra_heads = sum(max(0, h - base_heads) for h in layer_n_heads)

    sm_meta = manifest.get("skill_manifest_meta") or {}
    latch_heads = sm_meta.get("nabi_latch_heads") or []
    modes = [str(lh.get("mode", "bos_sink_latch")) for lh in latch_heads]
    linked_pipelines = manifest.get("linked_pipelines") or []
    linked_phrases = manifest.get("linked_phrases") or []
    linked_skills = manifest.get("linked_skills") or []

    symbols: list[str] = []
    for p in linked_pipelines:
        if "symbol" in p:
            symbols.append(str(p["symbol"]))
    for p in linked_phrases:
        if "symbol" in p:
            symbols.append(str(p["symbol"]))
    for s in linked_skills:
        if "symbol" in s:
            symbols.append(str(s["symbol"]))

    if "recency_sr_latch_multiturn" in modes:
        badge = "RECENCY SR-LATCH (v5)"
    elif "sr_latch_multiturn" in modes:
        badge = f"SR-LATCH (v4, {len(linked_pipelines)} skills)"
    elif "bos_sink_latch" in modes:
        badge = "BOS-SINK LATCH (v3)"
    elif linked_pipelines:
        badge = f"PIPELINE ({len(linked_pipelines)})"
    elif linked_phrases or linked_skills:
        badge = f"LINKED ({len(linked_phrases) + len(linked_skills)})"
    else:
        badge = "BASE MODEL"

    return {
        "id": bundle_id,
        "name": bundle_path.name,
        "path": str(bundle_path),
        "is_zip": bundle_path.is_file(),
        "badge": badge,
        "n_layers": n_layers,
        "d_model": int(cfg["d_model"]),
        "base_n_heads": base_heads,
        "d_head": int(cfg["d_model"]) // base_heads,
        "vocab_size": int(cfg["vocab_size"]),
        "seq_len": int(cfg["seq_len"]),
        "layer_d_ff": layer_d_ff,
        "layer_n_heads": layer_n_heads,
        "extra_nabi_heads": extra_heads,
        "nabi_latch_modes": modes,
        "linked_pipeline_count": len(linked_pipelines),
        "linked_total_count": len(symbols),
        "skills_preview": symbols[:12],
        "manifest_name": sm_meta.get("name"),
        "manifest_version": sm_meta.get("manifest_version"),
        "weights_sha256_short": str(manifest.get("weights_sha256", ""))[:19],
    }


def discover_bundles(
    models_dir: Path | None = None,
    extra_paths: list[Path] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    candidates: list[Path] = []
    if extra_paths:
        for p in extra_paths:
            rp = p.resolve()
            if rp.exists() and rp not in candidates:
                candidates.append(rp)
    if models_dir is not None and models_dir.exists():
        for entry in sorted(models_dir.iterdir(), key=lambda x: x.name.lower()):
            rp = entry.resolve()
            if rp not in candidates:
                candidates.append(rp)

    summaries: list[dict[str, Any]] = []
    id_to_path: dict[str, Path] = {}
    for cand in candidates:
        manifest = _read_manifest_only(cand)
        if manifest is None:
            continue
        bid = cand.name
        if bid in id_to_path:
            bid = f"{cand.parent.name}/{cand.name}"
        id_to_path[bid] = cand
        summaries.append(summarize_bundle_manifest(bid, cand, manifest))

    # Prefer recency / srlatch / base at the top for ergonomics
    def _sort_key(item: dict[str, Any]) -> tuple[int, str]:
        name = item["name"].lower()
        if "recency" in name:
            return (0, name)
        if name.endswith("-srlatch"):
            return (1, name)
        if "srlatch-scale-100" in name:
            return (2, name)
        if name.endswith(".zip"):
            return (3, name)
        return (4, name)

    summaries.sort(key=_sort_key)
    return summaries, id_to_path


# ---------------------------------------------------------------------------
# LRU Engine Cache
# ---------------------------------------------------------------------------


class BundleEngineCache:
    """Thread-safe LRU cache holding up to `max_loaded` verified FastF32CausalLM engines."""

    def __init__(self, max_loaded: int = 2) -> None:
        self.max_loaded = max(1, int(max_loaded))
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[FastF32CausalLM, dict[str, Any], float]] = OrderedDict()

    def loaded_ids(self) -> list[str]:
        with self._lock:
            return list(self._cache.keys())

    def get(self, bundle_id: str, bundle_path: Path) -> tuple[FastF32CausalLM, dict[str, Any], float]:
        with self._lock:
            if bundle_id in self._cache:
                self._cache.move_to_end(bundle_id)
                return self._cache[bundle_id]

        # Load and SHA-256 verify outside lock? Keep serialized so two simultaneous requests
        # don't double-load 374MB into RAM.
        with self._lock:
            if bundle_id in self._cache:
                self._cache.move_to_end(bundle_id)
                return self._cache[bundle_id]
            t0 = time.perf_counter()
            with open_bundle_dir(bundle_path) as bdir:
                manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
                engine = FastF32CausalLM(bdir)
            load_ms = (time.perf_counter() - t0) * 1000.0
            while len(self._cache) >= self.max_loaded:
                self._cache.popitem(last=False)
            self._cache[bundle_id] = (engine, manifest, load_ms)
            return engine, manifest, load_ms


# ---------------------------------------------------------------------------
# Prompt Builder & Bit-Exact NABI X-Ray Telemetry Generation
# ---------------------------------------------------------------------------


def build_chat_prompt(
    history: list[dict[str, str]],
    user_message: str,
    *,
    multi_turn: bool = True,
    raw_mode: bool = False,
) -> str:
    if raw_mode:
        return user_message
    parts: list[str] = []
    if multi_turn and history:
        for turn in history:
            u = str(turn.get("user", "")).strip()
            a = str(turn.get("assistant", "")).strip()
            if u:
                parts.append(f"user: {u}\nassistant: {a}\n")
    parts.append(f"user: {user_message.strip()}\nassistant: ")
    return "".join(parts)


def _extract_monitored_lanes(manifest: dict[str, Any]) -> tuple[dict[int, dict[int, tuple[str, str]]], list[dict[str, Any]]]:
    """Maps `layer_idx -> {lane_idx: (role, label)}` and extracts NABI latch head specs."""
    lane_map: dict[int, dict[int, tuple[str, str]]] = {}

    def _add(layer: int, lanes: list[int], role: str, label: str) -> None:
        bucket = lane_map.setdefault(int(layer), {})
        for idx in lanes:
            bucket[int(idx)] = (role, label)

    for pp in manifest.get("linked_pipelines") or []:
        sym = str(pp.get("symbol", "pipeline"))
        if "detector_layer" in pp:
            _add(int(pp["detector_layer"]), [int(x) for x in pp.get("detector_lanes") or []], "detector", sym)
        if pp.get("multiturn_detector_layer") is not None:
            _add(
                int(pp["multiturn_detector_layer"]),
                [int(x) for x in pp.get("multiturn_detector_lanes") or []],
                "multiturn_detector",
                sym,
            )
        if "generator_layer" in pp:
            _add(int(pp["generator_layer"]), [int(x) for x in pp.get("generator_lanes") or []], "generator", sym)

    n_layers = int(manifest["model_config"]["n_layers"])
    for ph in manifest.get("linked_phrases") or []:
        sym = str(ph.get("symbol", "phrase"))
        _add(n_layers - 1, [int(x) for x in ph.get("lanes") or []], "generator", sym)
    for sk in manifest.get("linked_skills") or []:
        sym = str(sk.get("symbol", "skill"))
        if sk.get("lane_idx") is not None:
            _add(n_layers - 1, [int(sk["lane_idx"])], "generator", sym)

    sm_meta = manifest.get("skill_manifest_meta") or {}
    latch_specs: list[dict[str, Any]] = list(sm_meta.get("nabi_latch_heads") or [])
    for lh in latch_specs:
        w_li = lh.get("watch_layer")
        if w_li is not None:
            _add(int(w_li), [int(x) for x in lh.get("reset_lanes") or []], "reset_gate", "nabi::reset_gate")
            _add(int(w_li), [int(x) for x in lh.get("active_gate_lanes") or []], "active_gate", "nabi::active_gate")
        c_li = lh.get("clock_layer")
        if c_li is not None:
            _add(int(c_li), [int(x) for x in lh.get("clock_cancel_lanes") or []], "clock_cancel", "nabi::clock_cancel")

    return lane_map, latch_specs


def _decode_token_snippet(engine: FastF32CausalLM, token_ids: list[int], pos: int) -> str:
    if pos < 0 or pos >= len(token_ids):
        return ""
    tid = token_ids[pos]
    if tid == 1:
        return "<BOS>"
    if tid == 2:
        return "<EOS>"
    if tid == 0:
        return "<PAD>"
    lo = max(0, pos - 2)
    hi = min(len(token_ids), pos + 3)
    for s in range(pos, lo - 1, -1):
        for e in range(pos + 1, hi + 1):
            try:
                txt = engine.tokenizer.decode(token_ids[s:e], strip_special=True)
                if txt:
                    return txt.replace("\n", "\\n")
            except Exception:
                continue
    return f"tok#{tid}"


def generate_with_nabi_telemetry(
    engine: FastF32CausalLM,
    manifest: dict[str, Any],
    prompt: str,
    *,
    max_new_tokens: int = 64,
    strategy: str = "greedy",
    temperature: float = 0.8,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int = 42,
    on_text_chunk: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Runs FastF32CausalLM bit-identically while capturing live NABI telemetry."""
    prompt_ids = engine.tokenizer.encode(prompt, add_bos=True, add_eos=False)
    if len(prompt_ids) >= engine.seq_len:
        prompt_ids = prompt_ids[-(engine.seq_len - 1) :]
    rng = ParkMillerRng(seed)

    lane_map, latch_specs = _extract_monitored_lanes(manifest)
    # Build lookup of monitored attention heads: (layer_idx, head_idx) -> role_name
    head_monitors: dict[tuple[int, int], tuple[str, dict[str, Any]]] = {}
    for idx, lh in enumerate(latch_specs):
        if lh.get("watch_layer") is not None and lh.get("watch_head_idx") is not None:
            head_monitors[(int(lh["watch_layer"]), int(lh["watch_head_idx"]))] = (f"watch_head[{idx}]", lh)
        if lh.get("clock_layer") is not None and lh.get("clock_head_idx") is not None:
            head_monitors[(int(lh["clock_layer"]), int(lh["clock_head_idx"]))] = (f"clock_head[{idx}]", lh)
        hids = lh.get("head_indices") or [lh.get("head_idx")]
        for si, hi in enumerate(hids):
            if hi is not None:
                tag = f"latch_head[{idx}]" if len(hids) == 1 else f"latch_head[{idx}].shard{si}"
                head_monitors[(int(lh["latch_layer"]), int(hi))] = (tag, lh)

    # Telemetry accumulators
    role_stats: dict[str, dict[str, Any]] = {}
    skill_stats: dict[str, dict[str, Any]] = {}
    reset_positions_prefill: set[int] = set()
    detector_positions_prefill: set[int] = set()
    latch_attention_prefill: list[dict[str, Any]] = []

    def _record_ff_fires(layer_idx: int, ff_mat: np.ndarray, is_prefill: bool) -> None:
        mon = lane_map.get(layer_idx)
        if not mon:
            return
        lanes = list(mon.keys())
        sub = ff_mat[:, lanes] if ff_mat.ndim == 2 else ff_mat[lanes][None, :]
        # Check non-zero activations (> 0.0f32 since ReLU output)
        max_per_col = np.max(sub, axis=0)
        nz_cols = np.where(max_per_col > 0.0)[0]
        for ci in nz_cols:
            lane_i = lanes[int(ci)]
            role, label = mon[lane_i]
            col_vals = sub[:, int(ci)]
            pos_nz = np.where(col_vals > 0.0)[0]
            fire_cnt = int(pos_nz.size)
            max_val = float(max_per_col[int(ci)])
            rs = role_stats.setdefault(
                role,
                {"role": role, "prefill_fires": 0, "decode_fires": 0, "max_activation": 0.0, "layers": set()},
            )
            if is_prefill:
                rs["prefill_fires"] += fire_cnt
                if role == "reset_gate":
                    for p in pos_nz:
                        reset_positions_prefill.add(int(p))
                elif role in ("detector", "multiturn_detector"):
                    for p in pos_nz:
                        detector_positions_prefill.add(int(p))
            else:
                rs["decode_fires"] += fire_cnt
            rs["max_activation"] = max(rs["max_activation"], max_val)
            rs["layers"].add(layer_idx)

            if not label.startswith("nabi::"):
                ss = skill_stats.setdefault(
                    label,
                    {
                        "symbol": label,
                        "detector_fires": 0,
                        "multiturn_detector_fires": 0,
                        "generator_fires": 0,
                        "max_activation": 0.0,
                    },
                )
                if role == "detector":
                    ss["detector_fires"] += fire_cnt
                elif role == "multiturn_detector":
                    ss["multiturn_detector_fires"] += fire_cnt
                elif role == "generator":
                    ss["generator_fires"] += fire_cnt
                ss["max_activation"] = max(ss["max_activation"], max_val)

    # --- Prefill (exact FastF32CausalLM math) ---
    t0 = time.perf_counter()
    t_len = len(prompt_ids)
    h = engine.tok_emb[prompt_ids] + engine.pos_emb[:t_len]
    kv_cache: list[tuple[np.ndarray, np.ndarray]] = []
    causal_mask = np.triu(np.full((t_len, t_len), np.float32(-1e30), dtype=np.float32), k=1)

    for li, lay in enumerate(engine.layers):
        ln1 = engine._ln(h, engine.eps)
        q = np.einsum("td,hdk->htk", ln1, lay.w_q)
        k = np.einsum("td,hdk->htk", ln1, lay.w_k)
        v = np.einsum("td,hdk->htk", ln1, lay.w_v)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * engine.scale + causal_mask
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        exps = np.exp(scores)
        weights = exps / np.sum(exps, axis=-1, keepdims=True)

        # Capture monitored NABI head attention at final prompt position (-1)
        n_h_lay = int(lay.w_q.shape[0])
        for hi in range(n_h_lay):
            mon_h = head_monitors.get((li, hi))
            if mon_h is not None:
                tag, lh = mon_h
                w_last = weights[hi, -1, :]  # [T]
                bos_w = float(w_last[0])
                top_pos = int(np.argmax(w_last))
                top_w = float(w_last[top_pos])
                if t_len > 1:
                    sub_w = w_last[1:]
                    nb_rel = int(np.argmax(sub_w))
                    top_nb_pos = nb_rel + 1
                    top_nb_w = float(sub_w[nb_rel])
                else:
                    top_nb_pos = 0
                    top_nb_w = 0.0
                if tag.startswith("clock_head"):
                    state = "CLOCK (Uniform)"
                elif bos_w >= 0.5:
                    state = "IDLE (BOS Sink)"
                elif top_pos in reset_positions_prefill:
                    state = "UNLATCHED (Turn Reset)"
                elif top_pos in detector_positions_prefill:
                    state = "LATCHED (SET)"
                else:
                    state = "ACTIVE"
                latch_attention_prefill.append(
                    {
                        "name": tag,
                        "mode": str(lh.get("mode", "bos_sink_latch")),
                        "layer": li,
                        "head_idx": hi,
                        "state": state,
                        "bos_weight": round(bos_w, 6),
                        "top_pos": top_pos,
                        "top_weight": round(top_w, 6),
                        "top_token_snippet": _decode_token_snippet(engine, prompt_ids, top_pos),
                        "top_non_bos_pos": top_nb_pos,
                        "top_non_bos_weight": round(top_nb_w, 6),
                        "top_non_bos_snippet": _decode_token_snippet(engine, prompt_ids, top_nb_pos),
                    }
                )

        ctx = np.matmul(weights, v)
        attn_sum = np.einsum("htk,hkd->td", ctx, lay.w_o)
        h1 = h + attn_sum
        ln2 = engine._ln(h1, engine.eps)
        ff = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
        _record_ff_fires(li, ff, is_prefill=True)
        h = h1 + (ff @ lay.w_2 + lay.b_2)

        k_buf = np.zeros((n_h_lay, engine.seq_len, engine.d_head), dtype=np.float32)
        v_buf = np.zeros((n_h_lay, engine.seq_len, engine.d_head), dtype=np.float32)
        k_buf[:, :t_len, :] = k
        v_buf[:, :t_len, :] = v
        kv_cache.append((k_buf, v_buf))

    logits = (h[-1] @ engine.w_lm + engine.b_lm).astype(np.float64)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    # --- Incremental Decode Loop (exact FastF32CausalLM math) ---
    generated: list[int] = []
    emitted_len = 0
    stop_reason = "max_new_tokens"
    pos = len(prompt_ids)

    t_dec0 = time.perf_counter()
    for step in range(max_new_tokens):
        next_tid = select_next_token(
            logits,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            rng=rng,
        )
        generated.append(next_tid)

        if on_text_chunk is not None and next_tid != EOS_ID:
            try:
                cur_text = engine.tokenizer.decode(generated, strip_special=True)
                if len(cur_text) > emitted_len:
                    on_text_chunk(cur_text[emitted_len:])
                    emitted_len = len(cur_text)
            except Exception:
                pass

        if next_tid == EOS_ID:
            stop_reason = "eos"
            break
        if step + 1 >= max_new_tokens:
            stop_reason = "max_new_tokens"
            break
        if pos >= engine.seq_len:
            stop_reason = "context_limit"
            break

        h_step = engine.tok_emb[next_tid] + engine.pos_emb[pos]
        cur_len = pos + 1
        for li, lay in enumerate(engine.layers):
            ln1 = engine._ln(h_step, engine.eps)
            q = np.einsum("d,hdk->hk", ln1, lay.w_q)
            k_new = np.einsum("d,hdk->hk", ln1, lay.w_k)
            v_new = np.einsum("d,hdk->hk", ln1, lay.w_v)
            k_buf, v_buf = kv_cache[li]
            k_buf[:, pos, :] = k_new
            v_buf[:, pos, :] = v_new
            k_view = k_buf[:, :cur_len, :]
            v_view = v_buf[:, :cur_len, :]
            scores = np.einsum("hk,htk->ht", q, k_view) * engine.scale
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            exps = np.exp(scores)
            weights = exps / np.sum(exps, axis=-1, keepdims=True)
            ctx = np.einsum("ht,htk->hk", weights, v_view)
            attn_sum = np.einsum("hk,hkd->d", ctx, lay.w_o)
            h1 = h_step + attn_sum
            ln2 = engine._ln(h1, engine.eps)
            ff = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
            _record_ff_fires(li, ff, is_prefill=False)
            h_step = h1 + (ff @ lay.w_2 + lay.b_2)
        logits = (h_step @ engine.w_lm + engine.b_lm).astype(np.float64)
        pos += 1

    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
    decoded_text = ""
    for trim in range(min(4, len(generated) + 1)):
        sub_ids = generated[: len(generated) - trim] if trim > 0 else generated
        try:
            decoded_text = engine.tokenizer.decode(sub_ids, strip_special=True)
            break
        except Exception:
            continue
    if not decoded_text and generated:
        decoded_text = "<incomplete_utf8_generation>"

    tok_per_sec = len(generated) / max(decode_ms / 1000.0, 1e-6)
    roles_out = []
    total_dead_fires = 0
    for rname in ("detector", "multiturn_detector", "reset_gate", "active_gate", "clock_cancel", "generator"):
        if rname in role_stats:
            rs = role_stats[rname]
            tot = int(rs["prefill_fires"] + rs["decode_fires"])
            total_dead_fires += tot
            roles_out.append(
                {
                    "role": rname,
                    "prefill_fires": int(rs["prefill_fires"]),
                    "decode_fires": int(rs["decode_fires"]),
                    "total_fires": tot,
                    "max_activation": round(float(rs["max_activation"]), 4),
                    "layers": sorted(int(x) for x in rs["layers"]),
                }
            )

    fired_skills = sorted(
        skill_stats.values(),
        key=lambda s: (-(s["generator_fires"] + s["detector_fires"] + s["multiturn_detector_fires"]), s["symbol"]),
    )
    for fs in fired_skills:
        fs["max_activation"] = round(float(fs["max_activation"]), 4)

    return {
        "prompt": prompt,
        "prompt_tokens": len(prompt_ids),
        "decoded_text": decoded_text,
        "generated_tokens": len(generated),
        "stop_reason": stop_reason,
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "tok_per_sec": round(tok_per_sec, 2),
        "telemetry": {
            "sha256_verified": True,
            "monitored_lane_count": sum(len(v) for v in lane_map.values()),
            "total_dead_lane_fires": total_dead_fires,
            "zero_dead_lane_fires": total_dead_fires == 0,
            "roles": roles_out,
            "fired_skills": fired_skills,
            "latch_attention": latch_attention_prefill,
            "layer_n_heads": engine.layer_n_heads,
            "layer_d_ff": engine.layer_d_ff,
        },
    }


# ---------------------------------------------------------------------------
# Single-File Frontend HTML/CSS/JS
# ---------------------------------------------------------------------------

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Nerune NABI Chat &amp; X-Ray Studio</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #121826;
    --panel-2: #182033;
    --border: #26324a;
    --text: #e6edf7;
    --muted: #93a3bd;
    --accent: #60a5fa;
    --accent-2: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
    --purple: #a78bfa;
    --radius: 12px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: "Segoe UI", "Hiragino Sans", "Yu Gothic UI", system-ui, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 14px; }
  .app {
    display: grid;
    grid-template-columns: 300px minmax(420px, 1fr) 340px;
    height: 100vh;
    overflow: hidden;
  }
  @media (max-width: 1120px) {
    .app { grid-template-columns: 260px 1fr; }
    .xray { display: none; }
  }
  aside, main { display: flex; flex-direction: column; min-height: 0; }
  .sidebar { background: var(--panel); border-right: 1px solid var(--border); padding: 14px; gap: 12px; overflow-y: auto; }
  .xray { background: var(--panel); border-left: 1px solid var(--border); padding: 14px; gap: 12px; overflow-y: auto; }
  .brand { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .brand h1 { font-size: 16px; margin: 0; letter-spacing: 0.02em; }
  .pill {
    display: inline-flex; align-items: center; gap: 4px;
    padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: #1e293b; color: var(--muted); border: 1px solid var(--border);
  }
  .pill.ok { background: rgba(52,211,153,0.14); color: var(--accent-2); border-color: rgba(52,211,153,0.35); }
  .pill.info { background: rgba(96,165,250,0.14); color: var(--accent); border-color: rgba(96,165,250,0.35); }
  .pill.warn { background: rgba(251,191,36,0.14); color: var(--warn); border-color: rgba(251,191,36,0.35); }
  .pill.purple { background: rgba(167,139,250,0.16); color: var(--purple); border-color: rgba(167,139,250,0.35); }
  .section {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 10px 12px; display: flex; flex-direction: column; gap: 8px;
  }
  .section-title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); font-weight: 700; }
  label { font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }
  select, input[type="number"], textarea {
    background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 9px; font-family: inherit; font-size: 13px; width: 100%;
  }
  select:focus, input:focus, textarea:focus { outline: none; border-color: var(--accent); }
  .row { display: flex; gap: 8px; align-items: center; }
  .row > * { flex: 1; }
  .check-row { display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--text); cursor: pointer; }
  .check-row input { width: auto; }
  button {
    background: #1f2a40; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 11px; font-size: 12px; font-weight: 600;
    cursor: pointer; transition: 0.12s ease;
  }
  button:hover { border-color: var(--accent); background: #253450; }
  button.primary { background: #2563eb; border-color: #3b82f6; color: #fff; }
  button.primary:hover { background: #1d4ed8; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .preset-btn { text-align: left; font-weight: 500; padding: 6px 9px; font-size: 12px; }
  .preset-btn span { display: block; font-size: 11px; color: var(--muted); }

  /* Center Chat */
  .chat-header {
    padding: 12px 18px; border-bottom: 1px solid var(--border); background: var(--panel);
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  }
  .messages { flex: 1; overflow-y: auto; padding: 18px; display: flex; flex-direction: column; gap: 14px; }
  .empty-state {
    margin: auto; max-width: 520px; text-align: center; color: var(--muted); line-height: 1.7;
    background: var(--panel); border: 1px dashed var(--border); border-radius: 16px; padding: 24px;
  }
  .msg-group { display: flex; flex-direction: column; gap: 8px; }
  .bubble {
    max-width: 86%; padding: 11px 14px; border-radius: 14px; line-height: 1.65;
    white-space: pre-wrap; word-break: break-word; border: 1px solid var(--border);
  }
  .bubble.user { align-self: flex-end; background: #1d3557; border-color: #2f4f7f; }
  .bubble.assistant { align-self: flex-start; background: var(--panel); cursor: pointer; }
  .bubble.assistant.selected { border-color: var(--accent); box-shadow: 0 0 0 1px rgba(96,165,250,0.4); }
  .ab-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; width: 100%; }
  .ab-grid .bubble.assistant { max-width: 100%; width: 100%; }
  .bubble-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 6px; flex-wrap: wrap; }
  .model-tag { font-size: 11px; font-weight: 700; color: var(--accent); font-family: var(--mono); }
  .bubble-meta { margin-top: 8px; display: flex; gap: 6px; flex-wrap: wrap; font-size: 11px; color: var(--muted); }
  .composer {
    border-top: 1px solid var(--border); background: var(--panel); padding: 12px 16px;
    display: flex; gap: 10px; align-items: flex-end;
  }
  .composer textarea { min-height: 46px; max-height: 140px; resize: vertical; }

  /* X-Ray Panel */
  .bar-wrap { background: var(--bg); border: 1px solid var(--border); border-radius: 6px; height: 8px; overflow: hidden; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--accent-2)); transition: width 0.2s; }
  .bar-fill.bos { background: #64748b; }
  .bar-fill.reset { background: var(--warn); }
  .kv-line { display: flex; justify-content: space-between; gap: 8px; font-size: 12px; }
  .kv-line code { font-family: var(--mono); color: var(--text); }
  .chips { display: flex; flex-wrap: wrap; gap: 4px; }
  .chip {
    font-family: var(--mono); font-size: 11px; padding: 2px 6px; border-radius: 6px;
    background: var(--bg); border: 1px solid var(--border); color: var(--muted);
  }
  .chip.hot { border-color: rgba(167,139,250,0.6); color: var(--purple); background: rgba(167,139,250,0.12); }
  details summary { cursor: pointer; font-size: 12px; color: var(--muted); }
  pre.raw-prompt {
    background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 8px;
    font-family: var(--mono); font-size: 11px; white-space: pre-wrap; max-height: 180px; overflow-y: auto; margin: 6px 0 0;
  }
  .status-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent-2); display: inline-block; }
  .status-dot.busy { background: var(--warn); animation: pulse 1s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
</style>
</head>
<body>
<div class="app">
  <!-- LEFT SIDEBAR -->
  <aside class="sidebar">
    <div class="brand">
      <h1>Nerune NABI Studio</h1>
      <span class="pill ok" id="serverBadge">LOCAL</span>
    </div>

    <div class="section">
      <div class="section-title">モデル選択（SHA-256 検証済）</div>
      <label>プライマリモデル
        <select id="primarySelect"></select>
      </label>
      <div id="primarySummary" class="chips"></div>
      <label>A/B 比較モデル（任意）
        <select id="compareSelect"><option value="">— 比較なし —</option></select>
      </label>
      <button id="refreshBtn" type="button">モデル一覧を再スキャン</button>
    </div>

    <div class="section">
      <div class="section-title">推論設定</div>
      <label class="check-row"><input type="checkbox" id="multiTurnChk" /> マルチターン履歴を維持</label>
      <div style="font-size:11px; color:var(--muted); margin-top:-4px;">※現 89M 素モデルは単一ターン SFT のため、連続質問テスト時は OFF 推奨</div>
      <label class="check-row"><input type="checkbox" id="rawPromptChk" /> 生プロンプト直接入力</label>
      <div class="row">
        <label>戦略
          <select id="strategySelect">
            <option value="greedy" selected>greedy</option>
            <option value="top_k">top_k</option>
            <option value="top_p">top_p</option>
            <option value="sample">sample</option>
          </select>
        </label>
        <label>最大トークン
          <input type="number" id="maxTokensInput" value="64" min="8" max="256" />
        </label>
      </div>
      <div class="row">
        <label>Temperature
          <input type="number" id="tempInput" value="0.7" min="0.1" max="2.0" step="0.1" />
        </label>
        <label>Seed
          <input type="number" id="seedInput" value="42" min="1" max="99999" />
        </label>
      </div>
    </div>

    <div class="section">
      <div class="section-title">ワンクリック検証プリセット</div>
      <button class="preset-btn" data-preset="nerune_intro">Nerune 自己紹介（登録スキル）<span>「自己紹介してください。」</span></button>
      <button class="preset-btn" data-preset="cerune_intro">Cerune 紹介（登録スキル）<span>「Ceruneとは何ですか？」</span></button>
      <button class="preset-btn" data-preset="nobunaga">織田信長（登録スキル）<span>「織田信長について教えてください。」</span></button>
      <button class="preset-btn" data-preset="paraphrase">未知の言い換え<span>「織田信長って誰？」</span></button>
      <button class="preset-btn" data-preset="hardneg">Hard Negative（非リンク監査）<span>「織田信長の家臣だった明智光秀って誰？」</span></button>
      <button class="preset-btn" data-preset="general">一般質問（非リンク・素モデル確認）<span>「富士山の標高は？」</span></button>
      <button class="preset-btn" data-preset="mt_reset">2ターン：SR-Latch リセット検証<span>Turn 1: 織田信長 → Turn 2: 富士山の標高は？</span></button>
      <button class="preset-btn" data-preset="mt_relatch">2ターン：Recency 再ラッチ検証<span>Turn 1: 富士山の標高は？ → Turn 2: 自己紹介</span></button>
    </div>

    <div class="section" id="skillsSection">
      <div class="section-title">リンク済みスキル</div>
      <div id="skillsList" class="chips"><span class="chip">なし（素モデル）</span></div>
    </div>
  </aside>

  <!-- CENTER CHAT -->
  <main>
    <div class="chat-header">
      <div class="row" style="flex:0 1 auto; gap:10px;">
        <span class="status-dot" id="statusDot"></span>
        <strong id="statusText">待機中</strong>
      </div>
      <div class="row" style="flex:0 1 auto; gap:8px;">
        <button id="clearBtn" type="button">会話をリセット</button>
      </div>
    </div>

    <div class="messages" id="messages">
      <div class="empty-state">
        <h3 style="margin-top:0; color:var(--text);">Nerune モデルの対話 &amp; NABI X-Ray テスター</h3>
        <p>左のメニューからモデル（例：<code>Nerune-89M-JA-v0.1.0-recency</code> や <code>-srlatch</code>）を選び、比較したい場合は <strong>A/B 比較モデル</strong> に素モデル <code>.zip</code> を指定してください。</p>
        <p style="font-size:12px;">各応答をクリックすると、右側の <strong>NABI X-Ray パネル</strong> で Latch ヘッドの注意重み（BOS / SET / RESET）や発火したスキル・デッドレーンをリアルタイムに確認できます。</p>
      </div>
    </div>

    <form class="composer" id="chatForm">
      <textarea id="promptInput" placeholder="質問を入力（Enter で送信 / Shift+Enter で改行）"></textarea>
      <button class="primary" id="sendBtn" type="submit" style="height:46px; min-width:86px;">送信</button>
    </form>
  </main>

  <!-- RIGHT X-RAY PANEL -->
  <aside class="xray">
    <div class="brand">
      <h1>NABI X-Ray 診断</h1>
      <span class="pill purple" id="xrayModeBadge">—</span>
    </div>

    <div class="section" id="xrayOverview">
      <div class="section-title">選択ターンのサマリー</div>
      <div class="kv-line"><span>対象モデル</span><code id="xModel">—</code></div>
      <div class="kv-line"><span>停止理由 / 速度</span><code id="xPerf">—</code></div>
      <div class="kv-line"><span>デッドレーン総発火</span><code id="xFires">—</code></div>
      <div class="kv-line"><span>SHA-256 検証</span><code id="xSha">—</code></div>
    </div>

    <div class="section">
      <div class="section-title">Latch / Watch / Clock ヘッド状態</div>
      <div id="xLatchList" style="display:flex; flex-direction:column; gap:8px; color:var(--muted); font-size:12px;">応答を生成すると表示されます</div>
    </div>

    <div class="section">
      <div class="section-title">発火したスキル &amp; 制御レーン</div>
      <div id="xSkillsList" style="display:flex; flex-direction:column; gap:6px; color:var(--muted); font-size:12px;">—</div>
      <div id="xRolesList" class="chips" style="margin-top:4px;"></div>
    </div>

    <div class="section">
      <div class="section-title">層構成（layer_n_heads / layer_d_ff）</div>
      <div id="xArchChips" class="chips">—</div>
      <details>
        <summary>送信した生プロンプトを表示</summary>
        <pre class="raw-prompt" id="xRawPrompt">—</pre>
      </details>
    </div>
  </aside>
</div>

<script>
const state = {
  bundles: [],
  history: [],
  turns: [],
  busy: false,
  selectedResult: null,
};

const els = {
  primarySelect: document.getElementById("primarySelect"),
  compareSelect: document.getElementById("compareSelect"),
  primarySummary: document.getElementById("primarySummary"),
  skillsList: document.getElementById("skillsList"),
  multiTurnChk: document.getElementById("multiTurnChk"),
  rawPromptChk: document.getElementById("rawPromptChk"),
  strategySelect: document.getElementById("strategySelect"),
  maxTokensInput: document.getElementById("maxTokensInput"),
  tempInput: document.getElementById("tempInput"),
  seedInput: document.getElementById("seedInput"),
  messages: document.getElementById("messages"),
  promptInput: document.getElementById("promptInput"),
  chatForm: document.getElementById("chatForm"),
  sendBtn: document.getElementById("sendBtn"),
  clearBtn: document.getElementById("clearBtn"),
  refreshBtn: document.getElementById("refreshBtn"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  xrayModeBadge: document.getElementById("xrayModeBadge"),
  xModel: document.getElementById("xModel"),
  xPerf: document.getElementById("xPerf"),
  xFires: document.getElementById("xFires"),
  xSha: document.getElementById("xSha"),
  xLatchList: document.getElementById("xLatchList"),
  xSkillsList: document.getElementById("xSkillsList"),
  xRolesList: document.getElementById("xRolesList"),
  xArchChips: document.getElementById("xArchChips"),
  xRawPrompt: document.getElementById("xRawPrompt"),
};

function setBusy(busy, label) {
  state.busy = busy;
  els.sendBtn.disabled = busy;
  els.statusDot.classList.toggle("busy", busy);
  els.statusText.textContent = label || (busy ? "推論中..." : "待機中");
}

function escapeHtml(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function updateSelectedBundleInfo() {
  const b = state.bundles.find(x => x.id === els.primarySelect.value);
  if (!b) return;
  els.primarySummary.innerHTML = [
    `<span class="chip hot">${escapeHtml(b.badge)}</span>`,
    `<span class="chip">L${b.n_layers} d${b.d_model}</span>`,
    `<span class="chip">+${b.extra_nabi_heads} NABI head</span>`,
    `<span class="chip">vocab ${b.vocab_size}</span>`,
  ].join("");
  if (b.skills_preview && b.skills_preview.length > 0) {
    const more = b.linked_total_count > b.skills_preview.length ? `<span class="chip">+${b.linked_total_count - b.skills_preview.length} more</span>` : "";
    els.skillsList.innerHTML = b.skills_preview.map(s => `<span class="chip hot">${escapeHtml(s)}</span>`).join("") + more;
  } else {
    els.skillsList.innerHTML = `<span class="chip">なし（素モデル）</span>`;
  }
}

async function loadBundles() {
  const res = await fetch("/api/bundles");
  const data = await res.json();
  state.bundles = data.bundles || [];
  const prevP = els.primarySelect.value;
  const prevC = els.compareSelect.value;

  els.primarySelect.innerHTML = state.bundles.map(b =>
    `<option value="${escapeHtml(b.id)}">${escapeHtml(b.name)} [${escapeHtml(b.badge)}]</option>`
  ).join("");
  els.compareSelect.innerHTML = `<option value="">— 比較なし —</option>` + state.bundles.map(b =>
    `<option value="${escapeHtml(b.id)}">${escapeHtml(b.name)} [${escapeHtml(b.badge)}]</option>`
  ).join("");

  if (prevP && state.bundles.some(b => b.id === prevP)) els.primarySelect.value = prevP;
  if (prevC && state.bundles.some(b => b.id === prevC)) els.compareSelect.value = prevC;
  updateSelectedBundleInfo();
}

function renderXray(bundleName, result) {
  state.selectedResult = result;
  const t = result.telemetry || {};
  els.xModel.textContent = bundleName;
  els.xPerf.textContent = `${result.stop_reason} · ${result.generated_tokens} tok · ${result.tok_per_sec} tok/s`;
  els.xFires.textContent = t.zero_dead_lane_fires
    ? `0（完全ゼロ / ${t.monitored_lane_count} 監視レーン）`
    : `${t.total_dead_lane_fires} fires（${t.monitored_lane_count} 監視レーン）`;
  els.xSha.textContent = t.sha256_verified ? "VERIFIED" : "UNVERIFIED";

  const latches = t.latch_attention || [];
  if (latches.length === 0) {
    els.xrayModeBadge.textContent = "NO LATCH";
    els.xLatchList.innerHTML = `<div style="color:var(--muted);">このモデルに NABI Latch ヘッドはありません</div>`;
  } else {
    const primaryLatch = latches[latches.length - 1];
    els.xrayModeBadge.textContent = primaryLatch.state;
    els.xLatchList.innerHTML = latches.map(lh => {
      const pct = Math.max(0, Math.min(100, lh.top_weight * 100));
      const barClass = lh.state.includes("IDLE") ? "bos" : (lh.state.includes("UNLATCHED") ? "reset" : "");
      return `
        <div style="background:var(--bg); border:1px solid var(--border); border-radius:8px; padding:8px;">
          <div class="kv-line"><strong>${escapeHtml(lh.name)} (L${lh.layer}.H${lh.head_idx})</strong><span class="pill ${barClass === 'bos' ? '' : (barClass === 'reset' ? 'warn' : 'ok')}">${escapeHtml(lh.state)}</span></div>
          <div style="font-size:11px; color:var(--muted); margin:4px 0;">
            BOS: <code>${lh.bos_weight.toFixed(4)}</code> · Top: <code>pos=${lh.top_pos} (${lh.top_weight.toFixed(4)})</code> 「${escapeHtml(lh.top_token_snippet)}」
          </div>
          <div class="bar-wrap"><div class="bar-fill ${barClass}" style="width:${pct.toFixed(1)}%"></div></div>
        </div>`;
    }).join("");
  }

  const skills = t.fired_skills || [];
  if (skills.length === 0) {
    els.xSkillsList.innerHTML = `<span class="pill ok">発火スキルなし（素モデル応答）</span>`;
  } else {
    els.xSkillsList.innerHTML = skills.map(s => `
      <div class="kv-line" style="background:var(--bg); border:1px solid var(--border); border-radius:6px; padding:5px 8px;">
        <code>${escapeHtml(s.symbol)}</code>
        <span style="color:var(--accent-2);">Det:${s.detector_fires}${s.multiturn_detector_fires ? `+MT:${s.multiturn_detector_fires}` : ""} / Gen:${s.generator_fires}</span>
      </div>`).join("");
  }

  const roles = t.roles || [];
  els.xRolesList.innerHTML = roles.map(r =>
    `<span class="chip hot">${escapeHtml(r.role)}: pre ${r.prefill_fires} / dec ${r.decode_fires} (max ${r.max_activation})</span>`
  ).join("");

  const nh = t.layer_n_heads || [];
  const dff = t.layer_d_ff || [];
  const baseH = nh.length ? Math.min(...nh) : 0;
  els.xArchChips.innerHTML = nh.map((h, i) => {
    const hot = h > baseH ? " hot" : "";
    return `<span class="chip${hot}">L${i}: H${h}/FF${dff[i] || ""}</span>`;
  }).join("");
  els.xRawPrompt.textContent = result.prompt || "";
}

async function streamOneModel(bundleId, bundleName, userText, historySnapshot, bubbleEl) {
  const textNode = bubbleEl.querySelector(".bubble-text");
  const metaNode = bubbleEl.querySelector(".bubble-meta");
  const badgeNode = bubbleEl.querySelector(".nabi-badge");
  textNode.textContent = "";
  metaNode.textContent = "モデル読み込み / Prefill 中...";

  const payload = {
    bundle_id: bundleId,
    message: userText,
    history: historySnapshot,
    multi_turn: els.multiTurnChk.checked,
    raw_mode: els.rawPromptChk.checked,
    strategy: els.strategySelect.value,
    max_new_tokens: parseInt(els.maxTokensInput.value, 10) || 64,
    temperature: parseFloat(els.tempInput.value) || 0.7,
    seed: parseInt(els.seedInput.value, 10) || 42,
  };

  const res = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const errTxt = await res.text();
    throw new Error(errTxt || `HTTP ${res.status}`);
  }

  const reader = res.body.getReader();
  const dec = new TextDecoder("utf-8");
  let buf = "";
  let finalResult = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let sep;
    while ((sep = buf.indexOf("\n\n")) !== -1) {
      const block = buf.slice(0, sep);
      buf = buf.slice(sep + 2);
      let evt = "message";
      let dataStr = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) evt = line.slice(6).trim();
        else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }
      if (!dataStr) continue;
      const obj = JSON.parse(dataStr);
      if (evt === "status") {
        metaNode.textContent = obj.text;
      } else if (evt === "token") {
        textNode.textContent += obj.chunk;
        els.messages.scrollTop = els.messages.scrollHeight;
      } else if (evt === "done") {
        finalResult = obj;
      } else if (evt === "error") {
        throw new Error(obj.error || "Unknown error");
      }
    }
  }

  if (finalResult) {
    textNode.textContent = finalResult.decoded_text;
    const t = finalResult.telemetry;
    const genRole = (t.roles || []).find(r => r.role === "generator");
    const genDecodeFires = genRole ? genRole.decode_fires : 0;
    const latches = t.latch_attention || [];
    const lastLatch = latches.length ? latches[latches.length - 1] : null;
    if (t.zero_dead_lane_fires) {
      badgeNode.className = "pill ok nabi-badge";
      badgeNode.textContent = "IDLE · 0 fire";
    } else if (lastLatch && lastLatch.state.includes("UNLATCHED") && genDecodeFires === 0) {
      badgeNode.className = "pill warn nabi-badge";
      badgeNode.textContent = "UNLATCHED · decode 0";
    } else {
      badgeNode.className = "pill purple nabi-badge";
      const syms = (t.fired_skills || []).map(s => s.symbol).join(", ") || "control";
      badgeNode.textContent = `NABI FIRED: ${syms}`;
    }
    metaNode.innerHTML = [
      `<span>stop: ${escapeHtml(finalResult.stop_reason)}</span>`,
      `<span>${finalResult.generated_tokens} tok</span>`,
      `<span>prefill ${finalResult.prefill_ms}ms</span>`,
      `<span>${finalResult.tok_per_sec} tok/s</span>`,
    ].join(" · ");
    bubbleEl.onclick = () => {
      document.querySelectorAll(".bubble.assistant.selected").forEach(el => el.classList.remove("selected"));
      bubbleEl.classList.add("selected");
      renderXray(bundleName, finalResult);
    };
  }
  return finalResult;
}

function makeAssistantBubble(bundleName) {
  const div = document.createElement("div");
  div.className = "bubble assistant";
  div.innerHTML = `
    <div class="bubble-head">
      <span class="model-tag">${escapeHtml(bundleName)}</span>
      <span class="pill nabi-badge">待機中</span>
    </div>
    <div class="bubble-text"></div>
    <div class="bubble-meta"></div>`;
  return div;
}

async function sendMessage(userText) {
  if (!userText.trim() || state.busy) return;
  const pId = els.primarySelect.value;
  if (!pId) return;
  const pBundle = state.bundles.find(b => b.id === pId);
  const cId = els.compareSelect.value;
  const cBundle = cId ? state.bundles.find(b => b.id === cId) : null;

  const empty = els.messages.querySelector(".empty-state");
  if (empty) empty.remove();

  const group = document.createElement("div");
  group.className = "msg-group";
  const uBubble = document.createElement("div");
  uBubble.className = "bubble user";
  uBubble.textContent = userText;
  group.appendChild(uBubble);

  const histSnapshot = state.history.slice();
  const pBubble = makeAssistantBubble(pBundle ? pBundle.name : pId);
  let cBubble = null;

  if (cBundle && cId !== pId) {
    const grid = document.createElement("div");
    grid.className = "ab-grid";
    cBubble = makeAssistantBubble(cBundle.name);
    grid.appendChild(pBubble);
    grid.appendChild(cBubble);
    group.appendChild(grid);
  } else {
    group.appendChild(pBubble);
  }
  els.messages.appendChild(group);
  els.messages.scrollTop = els.messages.scrollHeight;

  setBusy(true, `推論中: ${pBundle ? pBundle.name : pId}`);
  try {
    const pRes = await streamOneModel(pId, pBundle ? pBundle.name : pId, userText, histSnapshot, pBubble);
    if (pRes) {
      document.querySelectorAll(".bubble.assistant.selected").forEach(el => el.classList.remove("selected"));
      pBubble.classList.add("selected");
      renderXray(pBundle ? pBundle.name : pId, pRes);
      state.history.push({ user: userText, assistant: pRes.decoded_text });
    }
    if (cBubble && cBundle) {
      setBusy(true, `A/B 比較中: ${cBundle.name}`);
      await streamOneModel(cId, cBundle.name, userText, histSnapshot, cBubble);
    }
  } catch (err) {
    pBubble.querySelector(".bubble-meta").textContent = `エラー: ${err.message}`;
  } finally {
    setBusy(false, "待機中");
  }
}

function resetChat() {
  state.history = [];
  els.messages.innerHTML = `
    <div class="empty-state">
      <h3 style="margin-top:0; color:var(--text);">会話をリセットしました</h3>
      <p>新しいプロンプトを入力するか、左のワンクリック検証プリセットをお試しください。</p>
    </div>`;
}

els.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const txt = els.promptInput.value;
  if (!txt.trim()) return;
  els.promptInput.value = "";
  sendMessage(txt);
});

els.promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    els.chatForm.requestSubmit();
  }
});

els.primarySelect.addEventListener("change", updateSelectedBundleInfo);
els.clearBtn.addEventListener("click", resetChat);
els.refreshBtn.addEventListener("click", loadBundles);

document.querySelectorAll(".preset-btn").forEach(btn => {
  btn.addEventListener("click", async () => {
    if (state.busy) return;
    const p = btn.dataset.preset;
    els.rawPromptChk.checked = false;
    if (p === "nerune_intro") {
      await sendMessage("自己紹介してください。");
    } else if (p === "cerune_intro") {
      await sendMessage("Ceruneとは何ですか？");
    } else if (p === "nobunaga") {
      await sendMessage("織田信長について教えてください。");
    } else if (p === "paraphrase") {
      await sendMessage("織田信長って誰？");
    } else if (p === "hardneg") {
      await sendMessage("織田信長の家臣だった明智光秀って誰？");
    } else if (p === "general") {
      await sendMessage("富士山の標高は？");
    } else if (p === "mt_reset") {
      resetChat();
      els.multiTurnChk.checked = true;
      await sendMessage("織田信長について教えてください。");
      await sendMessage("富士山の標高は？");
    } else if (p === "mt_relatch") {
      resetChat();
      els.multiTurnChk.checked = true;
      await sendMessage("富士山の標高は？");
      await sendMessage("自己紹介をお願いします。");
    }
  });
});

loadBundles();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# App Controller & Threading HTTP Server
# ---------------------------------------------------------------------------


class NeruneChatApp:
    """Testable, socket-independent controller backing the Nerune Chat UI HTTP server."""

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        extra_bundles: list[Path] | None = None,
        max_loaded_models: int = 2,
    ) -> None:
        self.models_root = models_dir if models_dir is not None else (REPO_ROOT / "artifacts" / "models")
        self.extra_bundles = list(extra_bundles or [])
        self.cache = BundleEngineCache(max_loaded=max_loaded_models)
        self._registry_lock = threading.Lock()
        self._registry: dict[str, Path] = {}
        self.scan_bundles()

    def scan_bundles(self) -> list[dict[str, Any]]:
        summaries, id_map = discover_bundles(self.models_root, self.extra_bundles)
        loaded = set(self.cache.loaded_ids())
        for s in summaries:
            s["loaded"] = s["id"] in loaded
        with self._registry_lock:
            self._registry.clear()
            self._registry.update(id_map)
        return summaries

    def resolve_bundle(self, bundle_id: str) -> Path | None:
        with self._registry_lock:
            p = self._registry.get(bundle_id)
        if p is None:
            self.scan_bundles()
            with self._registry_lock:
                p = self._registry.get(bundle_id)
        return p

    def parse_chat_request(self, body: dict[str, Any]) -> tuple[str, Path, str, dict[str, Any]]:
        bundle_id = str(body.get("bundle_id", ""))
        bpath = self.resolve_bundle(bundle_id)
        if bpath is None:
            raise KeyError(f"Unknown bundle_id: {bundle_id}")
        message = str(body.get("message", ""))
        history = list(body.get("history") or [])
        multi_turn = bool(body.get("multi_turn", True))
        raw_mode = bool(body.get("raw_mode", False))
        strategy = str(body.get("strategy", "greedy"))
        max_new_tokens = max(1, min(256, int(body.get("max_new_tokens", 64))))
        temperature = float(body.get("temperature", 0.7))
        top_k = body.get("top_k")
        top_p = body.get("top_p")
        if strategy == "top_k" and top_k is None:
            top_k = 40
        if strategy == "top_p" and top_p is None:
            top_p = 0.9
        seed = int(body.get("seed", 42))
        prompt = build_chat_prompt(history, message, multi_turn=multi_turn, raw_mode=raw_mode)
        opts = {
            "max_new_tokens": max_new_tokens,
            "strategy": strategy,
            "temperature": temperature,
            "top_k": int(top_k) if top_k is not None else None,
            "top_p": float(top_p) if top_p is not None else None,
            "seed": seed,
        }
        return bundle_id, bpath, prompt, opts

    def handle_chat(
        self,
        body: dict[str, Any],
        *,
        on_status: Callable[[str], None] | None = None,
        on_text_chunk: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        bundle_id, bpath, prompt, opts = self.parse_chat_request(body)
        if on_status is not None:
            on_status(f"{bundle_id} を検証・ロード中...")
        engine, manifest, load_ms = self.cache.get(bundle_id, bpath)
        if on_status is not None:
            on_status(f"Prefill & 生成中... (load {load_ms:.0f}ms)")
        res = generate_with_nabi_telemetry(
            engine,
            manifest,
            prompt,
            max_new_tokens=opts["max_new_tokens"],
            strategy=opts["strategy"],
            temperature=opts["temperature"],
            top_k=opts["top_k"],
            top_p=opts["top_p"],
            seed=opts["seed"],
            on_text_chunk=on_text_chunk,
        )
        res["load_ms"] = round(load_ms, 2)
        return res


def make_chat_ui_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    models_dir: Path | None = None,
    extra_bundles: list[Path] | None = None,
    max_loaded_models: int = 2,
) -> ThreadingHTTPServer:
    app = NeruneChatApp(
        models_dir=models_dir,
        extra_bundles=extra_bundles,
        max_loaded_models=max_loaded_models,
    )

    class NeruneChatHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path in ("/", "/index.html"):
                body = INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/health":
                self._send_json({"ok": True, "loaded_models": app.cache.loaded_ids()})
                return
            if parsed.path == "/api/bundles":
                self._send_json({"bundles": app.scan_bundles(), "models_dir": str(app.models_root)})
                return
            self._send_json({"error": f"Not found: {parsed.path}"}, status=HTTPStatus.NOT_FOUND)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_POST(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path not in ("/api/chat", "/api/chat/stream"):
                self._send_json({"error": f"Not found: {parsed.path}"}, status=HTTPStatus.NOT_FOUND)
                return

            try:
                body = self._read_json_body()
                # Validate request before starting SSE stream headers
                app.parse_chat_request(body)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            except Exception as exc:
                self._send_json({"error": f"Invalid request: {exc}"}, status=HTTPStatus.BAD_REQUEST)
                return

            if parsed.path == "/api/chat":
                try:
                    res = app.handle_chat(body)
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            # SSE streaming endpoint: /api/chat/stream
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _emit(event_name: str, obj: Any) -> None:
                chunk = f"event: {event_name}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()

            try:
                res = app.handle_chat(
                    body,
                    on_status=lambda txt: _emit("status", {"text": txt}),
                    on_text_chunk=lambda txt: _emit("token", {"chunk": txt}),
                )
                _emit("done", res)
            except Exception as exc:
                try:
                    _emit("error", {"error": str(exc)})
                except Exception:
                    pass

    return ThreadingHTTPServer((host, port), NeruneChatHandler)


def serve_chat_ui(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    models_dir: Path | None = None,
    extra_bundles: list[Path] | None = None,
    max_loaded_models: int = 2,
    open_browser: bool = False,
) -> None:
    server = make_chat_ui_server(
        host=host,
        port=port,
        models_dir=models_dir,
        extra_bundles=extra_bundles,
        max_loaded_models=max_loaded_models,
    )
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"Nerune NABI Chat & X-Ray Studio running at {url}")
    print(f"Models directory: {models_dir or (REPO_ROOT / 'artifacts' / 'models')}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Nerune Chat UI server.")
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Nerune Interactive Chat & Live NABI X-Ray Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT / "artifacts" / "models",
        help="Directory scanned for nerune-tiny-chat-bundle-v1 bundles (.zip or dirs)",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        action="append",
        default=[],
        help="Additional bundle path(s) to include alongside --models-dir",
    )
    parser.add_argument(
        "--max-loaded",
        type=int,
        default=2,
        help="Maximum number of models cached simultaneously in RAM (default: 2)",
    )
    parser.add_argument("--open", action="store_true", help="Open browser automatically on startup")
    args = parser.parse_args()
    serve_chat_ui(
        host=args.host,
        port=args.port,
        models_dir=args.models_dir,
        extra_bundles=args.bundle,
        max_loaded_models=args.max_loaded,
        open_browser=args.open,
    )


if __name__ == "__main__":
    main()
