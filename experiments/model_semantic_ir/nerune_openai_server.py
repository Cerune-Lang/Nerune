r"""Local OpenAI-Compatible Nerune Circuit Overlay Gateway Server for `Pi` Agent Harness.

Serves a frozen HuggingFace Qwen2/Llama base model (e.g., `Qwen/Qwen2.5-Coder-3B-Instruct`)
with a verified Read-Only `nerune-circuit-overlay-v1` bundle (`AddedSwiGLUSlots` +
`AddedRoPEBusHead` with incremental KV-cache) behind a standard OpenAI `/v1/chat/completions`
HTTP API tailored for the `Pi` coding-agent harness (`~/.pi/agent/models.json`).

Features:
  - Exposes BOTH `<slug>-base` (overlay OFF) and `<slug>-patched` (overlay ON) from a single
    read-only base model instance in RAM, enabling live A/B switching via Pi's `/model` menu.
  - Fail-closed startup verification of `overlay_manifest.json` SHA-256 and `added_ffn_slots.npz` SHA-256.
  - Full SSE streaming (`stream: true`) and non-streaming (`stream: false`) chat completions.
  - Parses Qwen `<tool_call>{"name": ..., "arguments": ...}</tool_call>` blocks into standard
    OpenAI `tool_calls` JSON for Pi's `read / write / edit / bash` tool loop.
  - `--write-pi-config` safely writes/merges `~/.pi/agent/models.json`.

Usage:
  # 1. Write Pi models.json configuration
  python experiments/model_semantic_ir/nerune_openai_server.py --write-pi-config --port 8769

  # 2. Launch local server with a Colab-compiled overlay bundle
  python experiments/model_semantic_ir/nerune_openai_server.py \
      --base-model Qwen/Qwen2.5-Coder-3B-Instruct \
      --overlay-dir artifacts/models/Nerune-Qwen2.5-Coder-3B-Instruct-pi-overlay \
      --port 8769
"""

from __future__ import annotations

import argparse
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import uuid

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common_semantic_ir import verify_common_ir_document  # noqa: E402


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def verify_overlay_bundle_integrity(overlay_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fail-closed verification of `overlay_manifest.json` self-digest and `added_ffn_slots.npz` SHA-256."""
    man_path = overlay_dir / "overlay_manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"Missing overlay_manifest.json in {overlay_dir}")
    man_txt = man_path.read_text(encoding="utf-8")
    man = json.loads(man_txt)
    if man.get("schema") != "nerune-circuit-overlay-v1":
        raise ValueError(f"Unsupported overlay manifest schema `{man.get('schema')}`")
    stored_digest = str(man.get("content_digest_sha256", ""))
    marker = f'"content_digest_sha256": "{stored_digest}"'
    if not stored_digest.startswith("sha256:") or marker not in man_txt:
        raise ValueError("Overlay manifest content_digest_sha256 missing or non-canonical")
    blank = man_txt.replace(marker, '"content_digest_sha256": ""', 1)
    recomputed = _sha256_bytes(blank.encode("utf-8"))
    if recomputed != stored_digest:
        raise ValueError(f"Overlay manifest SHA-256 tamper detected: stored {stored_digest} != {recomputed}")

    npz_info = man.get("files", {}).get("added_ffn_slots_npz", {})
    npz_path = overlay_dir / str(npz_info.get("path", "added_ffn_slots.npz"))
    npz_bytes = npz_path.read_bytes()
    actual_sha = _sha256_bytes(npz_bytes)
    expected_sha = str(npz_info.get("sha256", ""))
    if actual_sha != expected_sha:
        raise ValueError(f"added_ffn_slots.npz SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

    with np.load(npz_path) as data:
        arrays = {k: np.array(data[k], copy=True) for k in data.files}
    return man, arrays


def parse_qwen_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extracts Qwen `<tool_call>{...}</tool_call>` blocks OR bare `{"name": ..., "arguments": ...}` JSON
    into standard OpenAI `tool_calls` objects.

    Returns `(cleaned_content, tool_calls)`.
    """
    calls: list[dict[str, Any]] = []
    for m in _TOOL_CALL_RE.finditer(text):
        raw_json = m.group(1).strip()
        try:
            obj = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        name = str(obj.get("name", "")).strip()
        if not name:
            continue
        args = obj.get("arguments", {})
        args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    if calls:
        cleaned = _TOOL_CALL_RE.sub("", text).strip()
        return cleaned, calls

    # Fallback: Qwen2.5-Coder-Instruct often emits bare `{"name": "...", "arguments": {...}}` JSON
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped, flags=re.DOTALL).strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str) and "arguments" in obj:
                name = obj["name"].strip()
                if name:
                    args = obj["arguments"]
                    args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                    calls.append(
                        {
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {"name": name, "arguments": args_str},
                        }
                    )
                    return "", calls
        except json.JSONDecodeError:
            pass
    return text.strip(), []


def build_pi_models_config(
    *,
    port: int = 8769,
    host: str = "127.0.0.1",
    model_prefix: str = "nerune-qwen-coder-3b",
    context_window: int = 32768,
    max_tokens: int = 4096,
    provider_name: str = "nerune-local",
) -> dict[str, Any]:
    """Builds Pi `~/.pi/agent/models.json` provider configuration exposing both Patched & Base."""
    return {
        "providers": {
            provider_name: {
                "baseUrl": f"http://{host}:{port}/v1",
                "api": "openai-completions",
                "apiKey": "nerune-local",
                "compat": {
                    "supportsDeveloperRole": False,
                },
                "models": [
                    {
                        "id": f"{model_prefix}-patched",
                        "name": f"Nerune Read-Only Overlay ({model_prefix})",
                        "contextWindow": context_window,
                        "maxTokens": max_tokens,
                    },
                    {
                        "id": f"{model_prefix}-base",
                        "name": f"Frozen Base ({model_prefix}, Overlay OFF)",
                        "contextWindow": context_window,
                        "maxTokens": max_tokens,
                    },
                ],
            }
        }
    }


def write_pi_models_config(config_path: Path, provider_cfg: dict[str, Any]) -> Path:
    """Safely merges the Nerune provider into `~/.pi/agent/models.json` without clobbering other providers."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if config_path.is_file():
        try:
            existing = json.loads(config_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
    providers = dict(existing.get("providers", {}))
    providers.update(provider_cfg["providers"])
    existing["providers"] = providers
    config_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return config_path


# ---------------------------------------------------------------------------
# Incremental KV-Cache RoPE Bus Head Math (NumPy Reference + PyTorch Runtime)
# ---------------------------------------------------------------------------


def rope_bus_step_numpy(
    ln1_step: np.ndarray,  # [T_new, d]
    *,
    w_q: np.ndarray,
    b_q: np.ndarray,
    w_k: np.ndarray,
    b_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    rotary_base: float,
    past_kv: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Exact causal AddedRoPEBusHead step with incremental `(K, V)` cache.

    Used for unit-testing full-sequence vs token-by-token KV-cache equivalence (`<= 1e-5`).
    """
    t_new = ln1_step.shape[0]
    d_h = w_q.shape[1]
    past_len = 0 if past_kv is None else int(past_kv[0].shape[0])

    pos = np.arange(past_len, past_len + t_new, dtype=np.float32)
    inv_freq = 1.0 / (rotary_base ** (np.arange(0, d_h, 2, dtype=np.float32) / np.float32(d_h)))
    freqs = np.outer(pos, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos = np.cos(emb).astype(np.float32)
    sin = np.sin(emb).astype(np.float32)

    q = (ln1_step.astype(np.float32) @ w_q + b_q).astype(np.float32)
    k = (ln1_step.astype(np.float32) @ w_k + b_k).astype(np.float32)
    v = (ln1_step.astype(np.float32) @ w_v).astype(np.float32)

    half = d_h // 2
    q_rot = np.concatenate([-q[:, half:], q[:, :half]], axis=-1)
    k_rot = np.concatenate([-k[:, half:], k[:, :half]], axis=-1)
    q = q * cos + q_rot * sin
    k = k * cos + k_rot * sin

    if past_kv is not None:
        k_all = np.concatenate([past_kv[0], k], axis=0)
        v_all = np.concatenate([past_kv[1], v], axis=0)
    else:
        k_all, v_all = k, v

    t_total = k_all.shape[0]
    sc = (q @ k_all.T) / np.float32(math.sqrt(float(d_h)))
    # Causal mask for query positions `past_len .. past_len + t_new - 1`
    q_idx = np.arange(past_len, past_len + t_new)[:, None]
    k_idx = np.arange(t_total)[None, :]
    sc = np.where(k_idx <= q_idx, sc, np.float32(-1e9))
    sc = sc - np.max(sc, axis=-1, keepdims=True)
    pr = np.exp(sc)
    pr = pr / np.sum(pr, axis=-1, keepdims=True)
    out = (pr @ v_all) @ w_o
    return out.astype(np.float32), (k_all, v_all)


# ---------------------------------------------------------------------------
# Live PyTorch Read-Only Overlay Serving Runtime (with Hooked KV-Cache)
# ---------------------------------------------------------------------------


class NeruneTorchServingRuntime:
    """Holds one read-only frozen HF Qwen2/Llama model + toggleable Nerune Circuit Overlay hooks."""

    def __init__(
        self,
        *,
        base_model: str,
        overlay_dir: Path | None,
        model_prefix: str = "nerune-qwen-coder-3b",
        device: str | None = None,
        load_in_4bit: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_prefix = model_prefix
        self.base_model_id = base_model
        self.overlay_enabled = False
        self._lock = threading.Lock()
        self._bus_kv_cache: dict[int, tuple[Any, Any]] = {}

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(0)
            self.dtype = torch.bfloat16 if major >= 8 else torch.float16
        else:
            # bfloat16 on modern x86 CPUs cuts RAM in half (~6.2 GB for 3B, ~15 GB for 7B) and accelerates oneDNN GEMM
            self.dtype = torch.bfloat16
            load_in_4bit = False
        self.load_in_4bit = bool(load_in_4bit)

        print(
            f"[Nerune Server] Loading base model `{base_model}` on {self.device} ({self.dtype}, 4bit={self.load_in_4bit})...",
            flush=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.dtype,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model,
                quantization_config=qcfg,
                torch_dtype=self.dtype,
                device_map={"": 0},
                low_cpu_mem_usage=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model, torch_dtype=self.dtype, low_cpu_mem_usage=True
            ).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        cfg = self.model.config
        self.d_head = int(cfg.hidden_size) // int(cfg.num_attention_heads)
        self.rotary_base = float(getattr(cfg, "rope_theta", 1000000.0))
        self._inv_freq = 1.0 / (
            self.rotary_base ** (torch.arange(0, self.d_head, 2, dtype=torch.float32, device=self.device) / float(self.d_head))
        )

        self.overlay_manifest: dict[str, Any] | None = None
        self.ffn_hooks: dict[int, tuple[Any, Any, Any]] = {}
        self.attn_hooks: dict[int, tuple[Any, Any, Any, Any, Any, Any]] = {}

        if overlay_dir is not None:
            man, arrs = verify_overlay_bundle_integrity(overlay_dir)
            self.overlay_manifest = man
            for li in man.get("added_layers", []):
                li = int(li)
                self.ffn_hooks[li] = (
                    torch.as_tensor(arrs[f"l{li}_w_gate"], dtype=torch.float32, device=self.device),
                    torch.as_tensor(arrs[f"l{li}_w_up"], dtype=torch.float32, device=self.device),
                    torch.as_tensor(arrs[f"l{li}_w_down"], dtype=torch.float32, device=self.device),
                )
            for li in man.get("added_attn_layers", []):
                li = int(li)
                self.attn_hooks[li] = (
                    torch.as_tensor(arrs[f"attn_l{li}_w_q"], dtype=torch.float32, device=self.device),
                    torch.as_tensor(arrs[f"attn_l{li}_b_q"], dtype=torch.float32, device=self.device),
                    torch.as_tensor(arrs[f"attn_l{li}_w_k"], dtype=torch.float32, device=self.device),
                    torch.as_tensor(arrs[f"attn_l{li}_b_k"], dtype=torch.float32, device=self.device),
                    torch.as_tensor(arrs[f"attn_l{li}_w_v"], dtype=torch.float32, device=self.device),
                    torch.as_tensor(arrs[f"attn_l{li}_w_o"], dtype=torch.float32, device=self.device),
                )
            self._install_hooks()
            print(
                f"[Nerune Server] Verified Read-Only Overlay `{man['name']}` | "
                f"FFN layers={sorted(self.ffn_hooks)} | RoPE Bus layers={sorted(self.attn_hooks)}",
                flush=True,
            )

    def _install_hooks(self) -> None:
        torch = self.torch
        F = torch.nn.functional

        for li, (wg, wu, wd) in self.ffn_hooks.items():
            def _make_mlp_hook(w_g: Any, w_u: Any, w_d: Any) -> Any:
                def _hook(_mod: Any, inputs: tuple[Any, ...], output: Any) -> Any:
                    if not self.overlay_enabled:
                        return output
                    x = inputs[0].float()
                    delta = (F.silu(x @ w_g) * (x @ w_u)) @ w_d
                    return output + delta.to(output.dtype)
                return _hook

            self.model.model.layers[li].mlp.register_forward_hook(_make_mlp_hook(wg, wu, wd))

        for li, (wq, bq_v, wk, bk_v, wv, wo) in self.attn_hooks.items():
            def _make_attn_hook(layer_i: int, w_q: Any, b_q: Any, w_k: Any, b_k: Any, w_v: Any, w_o: Any) -> Any:
                inv_sqrt = 1.0 / math.sqrt(float(self.d_head))

                def _hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
                    if not self.overlay_enabled:
                        return output
                    hs = kwargs.get("hidden_states", args[0] if args else None)
                    if hs is None:
                        return output
                    # hs: [B, T_new, d] (batch=1 for local serving)
                    x = hs[0].float()
                    t_new = x.shape[0]
                    past = self._bus_kv_cache.get(layer_i)
                    past_len = 0 if past is None else int(past[0].shape[0])

                    pos = torch.arange(past_len, past_len + t_new, dtype=torch.float32, device=self.device)
                    freqs = torch.outer(pos, self._inv_freq)
                    emb = torch.cat([freqs, freqs], dim=-1)
                    cos, sin = torch.cos(emb), torch.sin(emb)

                    q = x @ w_q + b_q
                    k = x @ w_k + b_k
                    v = x @ w_v
                    half = self.d_head // 2
                    q_rot = torch.cat([-q[:, half:], q[:, :half]], dim=-1)
                    k_rot = torch.cat([-k[:, half:], k[:, :half]], dim=-1)
                    q = q * cos + q_rot * sin
                    k = k * cos + k_rot * sin

                    if past is not None:
                        k_all = torch.cat([past[0], k], dim=0)
                        v_all = torch.cat([past[1], v], dim=0)
                    else:
                        k_all, v_all = k, v
                    self._bus_kv_cache[layer_i] = (k_all, v_all)

                    t_tot = k_all.shape[0]
                    sc = (q @ k_all.T) * inv_sqrt
                    q_idx = torch.arange(past_len, past_len + t_new, device=self.device)[:, None]
                    k_idx = torch.arange(t_tot, device=self.device)[None, :]
                    sc = sc.masked_fill(k_idx > q_idx, -1e9)
                    pr = torch.softmax(sc, dim=-1)
                    bus_out = (pr @ v_all) @ w_o  # [T_new, d]

                    if isinstance(output, tuple):
                        new_attn = output[0] + bus_out.unsqueeze(0).to(output[0].dtype)
                        return (new_attn,) + output[1:]
                    return output + bus_out.unsqueeze(0).to(output.dtype)

                return _hook

            self.model.model.layers[li].self_attn.register_forward_hook(
                _make_attn_hook(li, wq, bq_v, wk, bk_v, wv, wo), with_kwargs=True
            )

    def _format_messages(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
        norm_msgs: list[dict[str, Any]] = []
        for m in messages:
            role = str(m.get("role", "user"))
            if role == "developer":
                role = "system"
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    str(part.get("text", "")) for part in content if isinstance(part, dict) and part.get("type") == "text"
                )
            entry: dict[str, Any] = {"role": role, "content": str(content or "")}
            if m.get("tool_calls"):
                entry["tool_calls"] = m["tool_calls"]
            if m.get("tool_call_id"):
                entry["tool_call_id"] = m["tool_call_id"]
            if m.get("name"):
                entry["name"] = m["name"]
            norm_msgs.append(entry)

        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if tools:
            kwargs["tools"] = tools
        try:
            return self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
        except Exception:
            kwargs.pop("tools", None)
            return self.tokenizer.apply_chat_template(norm_msgs, **kwargs)

    def generate_chat(
        self,
        *,
        model_name: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> dict[str, Any]:
        torch = self.torch
        use_overlay = (self.overlay_manifest is not None) and (not model_name.endswith("-base"))
        prompt_text = self._format_messages(messages, tools)

        with self._lock:
            self.overlay_enabled = use_overlay
            self._bus_kv_cache.clear()
            inputs = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to(self.device)
            prompt_len = int(inputs["input_ids"].shape[1])

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max(1, int(max_tokens)),
                "use_cache": True,
                "pad_token_id": self.tokenizer.eos_token_id,
            }
            if temperature and float(temperature) > 1e-4:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)
            else:
                gen_kwargs["do_sample"] = False

            with torch.no_grad():
                out_ids = self.model.generate(**inputs, **gen_kwargs)[0][prompt_len:]
            self._bus_kv_cache.clear()

        raw_text = self.tokenizer.decode(out_ids, skip_special_tokens=True)
        content, tool_calls = parse_qwen_tool_calls(raw_text)
        completion_tokens = int(len(out_ids))
        return {
            "content": content,
            "tool_calls": tool_calls,
            "finish_reason": "tool_calls" if tool_calls else "stop",
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_len + completion_tokens,
            },
            "overlay_active": use_overlay,
        }


def make_openai_handler(runtime: NeruneTorchServingRuntime) -> type[BaseHTTPRequestHandler]:
    class OpenAIHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    {
                        "status": "ok",
                        "base_model": runtime.base_model_id,
                        "overlay_loaded": runtime.overlay_manifest is not None,
                        "overlay_name": runtime.overlay_manifest["name"] if runtime.overlay_manifest else None,
                    }
                )
                return
            if self.path in ("/v1/models", "/models"):
                now = int(time.time())
                models = [
                    {"id": f"{runtime.model_prefix}-patched", "object": "model", "created": now, "owned_by": "nerune"},
                    {"id": f"{runtime.model_prefix}-base", "object": "model", "created": now, "owned_by": "nerune"},
                ]
                self._send_json({"object": "list", "data": models})
                return
            self._send_json({"error": {"message": f"Not found: {self.path}"}}, status=404)

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json({"error": {"message": f"Not found: {self.path}"}}, status=404)
                return
            nbytes = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(nbytes).decode("utf-8"))
            model_name = str(body.get("model", f"{runtime.model_prefix}-patched"))
            messages = list(body.get("messages", []))
            tools = body.get("tools")
            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.95))
            stream = bool(body.get("stream", False))

            res = runtime.generate_chat(
                model_name=model_name,
                messages=messages,
                tools=tools,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            now = int(time.time())

            if not stream:
                msg: dict[str, Any] = {"role": "assistant", "content": res["content"] if res["content"] else None}
                if res["tool_calls"]:
                    msg["tool_calls"] = res["tool_calls"]
                self._send_json(
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": now,
                        "model": model_name,
                        "choices": [{"index": 0, "message": msg, "finish_reason": res["finish_reason"]}],
                        "usage": res["usage"],
                    }
                )
                return

            # OpenAI SSE Streaming response (compatible with Pi streaming client)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()

            def _emit(chunk: dict[str, Any]) -> None:
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

            delta: dict[str, Any] = {"role": "assistant"}
            if res["content"]:
                delta["content"] = res["content"]
            if res["tool_calls"]:
                delta["tool_calls"] = [
                    {"index": idx, **tc} for idx, tc in enumerate(res["tool_calls"])
                ]
            _emit(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": now,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
            )
            _emit(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": now,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": res["finish_reason"]}],
                    "usage": res["usage"],
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[Nerune OpenAI] {self.address_string()} - {fmt % args}", flush=True)

    return OpenAIHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Nerune Read-Only Overlay OpenAI-Compatible Server for Pi")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--overlay-dir", type=Path, default=None)
    parser.add_argument("--model-prefix", default="nerune-qwen-coder-3b")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--device", default=None)
    parser.add_argument("--load-in-4bit", action="store_true", help="Load frozen base model in bitsandbytes 4-bit NF4 (CUDA)")
    parser.add_argument("--write-pi-config", action="store_true", help="Write/merge ~/.pi/agent/models.json and exit")
    parser.add_argument("--pi-config-path", type=Path, default=Path.home() / ".pi" / "agent" / "models.json")
    args = parser.parse_args()

    if args.write_pi_config:
        cfg = build_pi_models_config(port=args.port, host=args.host, model_prefix=args.model_prefix)
        out = write_pi_models_config(args.pi_config_path, cfg)
        print(f"Wrote Pi models config to {out}")
        print(json.dumps(cfg, indent=2))
        return

    runtime = NeruneTorchServingRuntime(
        base_model=args.base_model,
        overlay_dir=args.overlay_dir,
        model_prefix=args.model_prefix,
        device=args.device,
        load_in_4bit=args.load_in_4bit,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_openai_handler(runtime))
    print(f"[Nerune Server] Listening on http://{args.host}:{args.port}/v1 (models: {args.model_prefix}-patched, {args.model_prefix}-base)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Nerune Server] Shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
