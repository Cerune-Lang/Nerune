"""Self-contained PyTorch implementation of Nerune's MultiLayerCausalTransformerLM.

Mathematical parity with `experiments/model_semantic_ir/phase8b_multilayer_causal_lm.py`:
  - Token embedding `tok_emb: [V, d_model]` + learned positional embedding `pos_emb: [T, d_model]`
  - L Pre-Norm Transformer layers:
      - Parameter-free row-wise LayerNorm (`F.layer_norm(..., weight=None, bias=None, eps=eps)`)
      - Causal Multi-Head Self-Attention with exact lower-triangular mask & `1/sqrt(d_head)` scale
      - Parameter-free row-wise LayerNorm + ReLU FFN (`w_1, b_1, w_2, b_2`)
      - Optional reserved dead FFN lane (`reserved_dead_ffn_idx`, e.g., `d_ff - 1` on final layer)
        kept bit-exact `0.0` across all gradient steps for post-training Nerune Neural HLS editing
  - Output projection WITHOUT final LayerNorm (`logits = h @ w_lm + b_lm`, avoiding CE10 coupling),
    with optional GPT-2 weight tying (`w_lm = tok_emb.T`).
  - Exact export to `nerune-tiny-chat-bundle-v1` (`manifest.json` + `tokenizer.ntok.json` + `model_weights.npz`
    in float64 with SHA-256 digests).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class NeruneModelConfig:
    vocab_size: int = 260
    seq_len: int = 128
    d_model: int = 192
    n_heads: int = 4
    d_ff: int = 384
    n_layers: int = 4
    eps: float = 1.0e-5
    tie_weights: bool = True
    reserve_final_dead_ffn_lane: bool = True

    @property
    def d_head(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        return self.d_model // self.n_heads

    @property
    def reserved_dead_ffn_idx(self) -> int | None:
        return (self.d_ff - 1) if self.reserve_final_dead_ffn_lane else None


MODEL_PRESETS: dict[str, dict[str, int]] = {
    # ~1.3M params (fast Colab T4 sanity check, ~2 min)
    "tiny": {"n_layers": 4, "d_model": 192, "n_heads": 4, "d_ff": 384, "seq_len": 128},
    # ~11M params (practical Japanese/English Tiny LM on Colab T4)
    "small": {"n_layers": 6, "d_model": 384, "n_heads": 6, "d_ff": 1536, "seq_len": 256},
    # ~26M params (stronger Nerune LM on Colab T4 / L4)
    "base": {"n_layers": 8, "d_model": 512, "n_heads": 8, "d_ff": 2048, "seq_len": 512},
    # ~45M params (Colab T4 16GB practical limit with fp16 AMP + grad checkpointing)
    "colab_t4_max": {"n_layers": 10, "d_model": 576, "n_heads": 9, "d_ff": 2304, "seq_len": 512},
    # ~125M params (GPT-2 Small class — Colab L4 24GB / A100 40GB practical limit)
    "colab_a100_max": {"n_layers": 12, "d_model": 768, "n_heads": 12, "d_ff": 3072, "seq_len": 512},
}


class NeruneCausalTransformerLayer(nn.Module):
    """Exact PyTorch counterpart of `CausalTransformerLayer` in phase8b_multilayer_causal_lm.py."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        eps: float = 1.0e-5,
        reserved_dead_ffn_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff
        self.eps = eps
        self.reserved_dead_ffn_idx = reserved_dead_ffn_idx

        base_std = 0.02
        resid_std = 0.02 / math.sqrt(2.0 * n_layers)

        self.w_q = nn.Parameter(torch.empty(n_heads, d_model, self.d_head))
        self.w_k = nn.Parameter(torch.empty(n_heads, d_model, self.d_head))
        self.w_v = nn.Parameter(torch.empty(n_heads, d_model, self.d_head))
        self.w_o = nn.Parameter(torch.empty(n_heads, self.d_head, d_model))
        self.w_1 = nn.Parameter(torch.empty(d_model, d_ff))
        self.b_1 = nn.Parameter(torch.zeros(d_ff))
        self.w_2 = nn.Parameter(torch.empty(d_ff, d_model))
        self.b_2 = nn.Parameter(torch.zeros(d_model))

        nn.init.normal_(self.w_q, mean=0.0, std=base_std)
        nn.init.normal_(self.w_k, mean=0.0, std=base_std)
        nn.init.normal_(self.w_v, mean=0.0, std=base_std)
        nn.init.normal_(self.w_o, mean=0.0, std=resid_std)
        nn.init.normal_(self.w_1, mean=0.0, std=base_std)
        nn.init.normal_(self.w_2, mean=0.0, std=resid_std)

        self.enforce_dead_lane_weights()

    @torch.no_grad()
    def enforce_dead_lane_weights(self) -> None:
        """Zeroes the reserved dead FFN lane so it stays bit-exact 0.0 for Neural HLS editing."""
        if self.reserved_dead_ffn_idx is not None:
            idx = self.reserved_dead_ffn_idx
            self.w_1[:, idx].zero_()
            self.b_1[idx].zero_()
            self.w_2[idx, :].zero_()

    @torch.no_grad()
    def zero_dead_lane_grads(self) -> None:
        if self.reserved_dead_ffn_idx is not None:
            idx = self.reserved_dead_ffn_idx
            if self.w_1.grad is not None:
                self.w_1.grad[:, idx].zero_()
            if self.b_1.grad is not None:
                self.b_1.grad[idx].zero_()
            if self.w_2.grad is not None:
                self.w_2.grad[idx, :].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        bsz, seq_len, d_model = x.shape
        ln1 = F.layer_norm(x, (d_model,), weight=None, bias=None, eps=self.eps)

        # Fused QKV GEMM mathematically identical to:
        #   q/k/v = einsum("btd,hdk->bhtk", ln1, w_q/w_k/w_v)
        wq_2d = self.w_q.permute(1, 0, 2).reshape(d_model, d_model)
        wk_2d = self.w_k.permute(1, 0, 2).reshape(d_model, d_model)
        wv_2d = self.w_v.permute(1, 0, 2).reshape(d_model, d_model)
        qkv = ln1 @ torch.cat((wq_2d, wk_2d, wv_2d), dim=1)
        q, k, v = qkv.split(d_model, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        # Exact causal scaled dot-product attention
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
        # Mathematically identical to: einsum("bhtk,hkd->btd", ctx, w_o)
        ctx_2d = ctx.transpose(1, 2).reshape(bsz, seq_len, d_model)
        attn_sum = ctx_2d @ self.w_o.reshape(d_model, d_model)

        h1 = x + attn_sum
        ln2 = F.layer_norm(h1, (d_model,), weight=None, bias=None, eps=self.eps)
        ff_act = F.relu(ln2 @ self.w_1 + self.b_1)
        h2 = h1 + (ff_act @ self.w_2 + self.b_2)
        return h2


class NeruneCausalTransformerLM(nn.Module):
    """Exact PyTorch counterpart of `MultiLayerCausalTransformerLM`."""

    def __init__(self, cfg: NeruneModelConfig, grad_checkpoint: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.grad_checkpoint = grad_checkpoint
        self.tok_emb = nn.Parameter(torch.empty(cfg.vocab_size, cfg.d_model))
        self.pos_emb = nn.Parameter(torch.empty(cfg.seq_len, cfg.d_model))
        nn.init.normal_(self.tok_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.layers = nn.ModuleList(
            [
                NeruneCausalTransformerLayer(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    n_layers=cfg.n_layers,
                    eps=cfg.eps,
                    reserved_dead_ffn_idx=(
                        cfg.reserved_dead_ffn_idx if li == cfg.n_layers - 1 else None
                    ),
                )
                for li in range(cfg.n_layers)
            ]
        )

        if cfg.tie_weights:
            self.w_lm_untied = None
        else:
            self.w_lm_untied = nn.Parameter(torch.empty(cfg.d_model, cfg.vocab_size))
            nn.init.normal_(self.w_lm_untied, mean=0.0, std=0.02)
        self.b_lm = nn.Parameter(torch.zeros(cfg.vocab_size))

    def get_w_lm(self) -> torch.Tensor:
        if self.cfg.tie_weights:
            return self.tok_emb.transpose(0, 1)
        assert self.w_lm_untied is not None
        return self.w_lm_untied

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: [B, T] (long)
        _, t = token_ids.shape
        if t > self.cfg.seq_len:
            raise ValueError(f"Sequence length {t} exceeds model seq_len={self.cfg.seq_len}")
        h = F.embedding(token_ids, self.tok_emb) + self.pos_emb[:t].unsqueeze(0)
        for layer in self.layers:
            if self.grad_checkpoint and self.training:
                h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
        logits = h @ self.get_w_lm() + self.b_lm
        return logits

    @torch.no_grad()
    def enforce_dead_lanes(self) -> None:
        for layer in self.layers:
            assert isinstance(layer, NeruneCausalTransformerLayer)
            layer.enforce_dead_lane_weights()

    @torch.no_grad()
    def zero_dead_lane_grads(self) -> None:
        for layer in self.layers:
            assert isinstance(layer, NeruneCausalTransformerLayer)
            layer.zero_dead_lane_grads()

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def export_numpy_weights(self, export_dtype: str = "float64") -> dict[str, np.ndarray]:
        """Exports all weights as contiguous NumPy arrays (`float64` or `float32`) matching `nerune-tiny-chat-bundle-v1`."""
        if export_dtype == "float64":
            tdtype = torch.float64
        elif export_dtype == "float32":
            tdtype = torch.float32
        else:
            raise ValueError(f"Unsupported export_dtype: {export_dtype} (use 'float64' or 'float32')")
        self.enforce_dead_lanes()
        w_lm = self.get_w_lm().detach().cpu().to(tdtype).numpy().copy()
        arrays: dict[str, np.ndarray] = {
            "tok_emb": self.tok_emb.detach().cpu().to(tdtype).numpy().copy(),
            "pos_emb": self.pos_emb.detach().cpu().to(tdtype).numpy().copy(),
            "w_lm": w_lm,
            "b_lm": self.b_lm.detach().cpu().to(tdtype).numpy().copy(),
        }
        for li, lay in enumerate(self.layers):
            assert isinstance(lay, NeruneCausalTransformerLayer)
            arrays[f"l{li}_wq"] = lay.w_q.detach().cpu().to(tdtype).numpy().copy()
            arrays[f"l{li}_wk"] = lay.w_k.detach().cpu().to(tdtype).numpy().copy()
            arrays[f"l{li}_wv"] = lay.w_v.detach().cpu().to(tdtype).numpy().copy()
            arrays[f"l{li}_wo"] = lay.w_o.detach().cpu().to(tdtype).numpy().copy()
            arrays[f"l{li}_w1"] = lay.w_1.detach().cpu().to(tdtype).numpy().copy()
            arrays[f"l{li}_b1"] = lay.b_1.detach().cpu().to(tdtype).numpy().copy()
            arrays[f"l{li}_w2"] = lay.w_2.detach().cpu().to(tdtype).numpy().copy()
            arrays[f"l{li}_b2"] = lay.b_2.detach().cpu().to(tdtype).numpy().copy()
        return arrays

    def export_numpy_weights_f64(self) -> dict[str, np.ndarray]:
        return self.export_numpy_weights(export_dtype="float64")

    @torch.no_grad()
    def load_from_numpy_weights(self, arrays: dict[str, np.ndarray]) -> None:
        """Loads weights from a `nerune-tiny-chat-bundle-v1` `.npz` dict (e.g. for Stage 2 Chat SFT)."""
        dev = self.tok_emb.device
        dt = self.tok_emb.dtype
        self.tok_emb.copy_(torch.from_numpy(arrays["tok_emb"]).to(device=dev, dtype=dt))
        self.pos_emb.copy_(torch.from_numpy(arrays["pos_emb"]).to(device=dev, dtype=dt))
        if not self.cfg.tie_weights and self.w_lm_untied is not None:
            self.w_lm_untied.copy_(torch.from_numpy(arrays["w_lm"]).to(device=dev, dtype=dt))
        self.b_lm.copy_(torch.from_numpy(arrays["b_lm"]).to(device=dev, dtype=dt))
        for li, lay in enumerate(self.layers):
            assert isinstance(lay, NeruneCausalTransformerLayer)
            lay.w_q.copy_(torch.from_numpy(arrays[f"l{li}_wq"]).to(device=dev, dtype=dt))
            lay.w_k.copy_(torch.from_numpy(arrays[f"l{li}_wk"]).to(device=dev, dtype=dt))
            lay.w_v.copy_(torch.from_numpy(arrays[f"l{li}_wv"]).to(device=dev, dtype=dt))
            lay.w_o.copy_(torch.from_numpy(arrays[f"l{li}_wo"]).to(device=dev, dtype=dt))
            lay.w_1.copy_(torch.from_numpy(arrays[f"l{li}_w1"]).to(device=dev, dtype=dt))
            lay.b_1.copy_(torch.from_numpy(arrays[f"l{li}_b1"]).to(device=dev, dtype=dt))
            lay.w_2.copy_(torch.from_numpy(arrays[f"l{li}_w2"]).to(device=dev, dtype=dt))
            lay.b_2.copy_(torch.from_numpy(arrays[f"l{li}_b2"]).to(device=dev, dtype=dt))
        self.enforce_dead_lanes()


def export_nerune_bundle(
    model: NeruneCausalTransformerLM,
    tokenizer_doc: dict[str, Any],
    tokenizer_canonical_json: str,
    bundle_dir: Path,
    training_metadata: dict[str, Any] | None = None,
    export_dtype: str = "float64",
) -> dict[str, Any]:
    """Exports a PyTorch Nerune LM into a SHA-256 verified `nerune-tiny-chat-bundle-v1` directory."""
    bundle_dir = Path(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    tok_path = bundle_dir / "tokenizer.ntok.json"
    tok_path.write_text(tokenizer_canonical_json, encoding="utf-8")

    weights_path = bundle_dir / "model_weights.npz"
    arrays = model.export_numpy_weights(export_dtype=export_dtype)
    np.savez(weights_path, **arrays)
    weights_sha = "sha256:" + hashlib.sha256(weights_path.read_bytes()).hexdigest()

    cfg = model.cfg
    manifest: dict[str, Any] = {
        "schema": "nerune-tiny-chat-bundle-v1",
        "model_config": {
            "vocab_size": cfg.vocab_size,
            "seq_len": cfg.seq_len,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "d_ff": cfg.d_ff,
            "n_layers": cfg.n_layers,
            "eps": float(cfg.eps),
            "tie_weights": bool(cfg.tie_weights),
            "reserved_dead_ffn_idx": cfg.reserved_dead_ffn_idx,
            "storage_dtype": export_dtype,
        },
        "tokenizer_digest_sha256": tokenizer_doc["content_digest_sha256"],
        "weights_sha256": weights_sha,
    }
    if training_metadata is not None:
        manifest["training_metadata"] = training_metadata

    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "bundle_dir": str(bundle_dir),
        "tokenizer_digest_sha256": tokenizer_doc["content_digest_sha256"],
        "weights_sha256": weights_sha,
        "param_count": model.parameter_count(),
        "model_config": asdict(cfg),
    }
