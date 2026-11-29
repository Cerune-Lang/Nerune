"""Phase 8b: Multi-Layer Trained Causal Transformer LM (Induction / Associative Recall Task) —
Multi-Layer Gauge Symmetry, Causal Prefix & KV-Cache Equivalence, Final-Layer vs
Intermediate-Layer Dead-Lane Editing (CE11 Downstream Causal Propagation), and Multi-Layer Scaling.

Theoretical & Literature Grounding:
  - Elhage et al. (2021): Multi-layer Transformer circuits & Q/K/V composition across layers
  - Olsson et al. (2022): In-context learning and Induction Heads requiring >= 2 layers
  - Radford et al. (2019, GPT-2): Multi-layer Pre-Norm Causal Transformer & autoregressive KV-cache
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np

from phase8a_trained_causal_transformer import (
    causal_softmax_backward,
    causal_softmax_forward,
    cross_entropy_logits_loss_and_grad,
    layer_norm_backward,
    layer_norm_forward,
)


@dataclass
class CausalTransformerLayer:
    d_model: int
    n_heads: int
    d_ff: int
    eps: float
    reserved_dead_ffn_idx: int | None
    w_q: np.ndarray  # [n_heads, d_model, d_head]
    w_k: np.ndarray  # [n_heads, d_model, d_head]
    w_v: np.ndarray  # [n_heads, d_model, d_head]
    w_o: np.ndarray  # [n_heads, d_head, d_model]
    w_1: np.ndarray  # [d_model, d_ff]
    b_1: np.ndarray  # [d_ff]
    w_2: np.ndarray  # [d_ff, d_model]
    b_2: np.ndarray  # [d_model]

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def forward_with_cache(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        d_h = self.d_head
        scale = 1.0 / math.sqrt(float(d_h))
        ln1, ln1_cache = layer_norm_forward(x, self.eps)
        attn_sum = np.zeros_like(x, dtype=np.float64)
        head_caches: list[dict] = []
        for h in range(self.n_heads):
            q = ln1 @ self.w_q[h]
            k = ln1 @ self.w_k[h]
            v = ln1 @ self.w_v[h]
            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
            weights = causal_softmax_forward(scores)
            ctx = np.matmul(weights, v)
            attn_sum = attn_sum + (ctx @ self.w_o[h])
            head_caches.append({"q": q, "k": k, "v": v, "weights": weights, "ctx": ctx})

        h1 = x + attn_sum
        ln2, ln2_cache = layer_norm_forward(h1, self.eps)
        ff_pre = ln2 @ self.w_1 + self.b_1
        ff_act = np.maximum(ff_pre, 0.0)
        h2 = h1 + (ff_act @ self.w_2 + self.b_2)
        return h2, {
            "x": x,
            "ln1": ln1,
            "ln1_cache": ln1_cache,
            "head_caches": head_caches,
            "h1": h1,
            "ln2": ln2,
            "ln2_cache": ln2_cache,
            "ff_pre": ff_pre,
            "ff_act": ff_act,
            "h2": h2,
        }

    def backward(self, dh2: np.ndarray, cache: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        d_h = self.d_head
        scale = 1.0 / math.sqrt(float(d_h))
        grads: dict[str, np.ndarray] = {
            "w_q": np.zeros_like(self.w_q),
            "w_k": np.zeros_like(self.w_k),
            "w_v": np.zeros_like(self.w_v),
            "w_o": np.zeros_like(self.w_o),
            "w_1": np.zeros_like(self.w_1),
            "b_1": np.zeros_like(self.b_1),
            "w_2": np.zeros_like(self.w_2),
            "b_2": np.zeros_like(self.b_2),
        }

        grads["w_2"] = np.einsum("btf,btd->fd", cache["ff_act"], dh2)
        grads["b_2"] = np.sum(dh2, axis=(0, 1))
        dff_pre = (dh2 @ self.w_2.T) * (cache["ff_pre"] > 0.0)
        grads["w_1"] = np.einsum("btd,btf->df", cache["ln2"], dff_pre)
        grads["b_1"] = np.sum(dff_pre, axis=(0, 1))
        dh1 = dh2 + layer_norm_backward(dff_pre @ self.w_1.T, cache["ln2_cache"])

        dln1 = np.zeros_like(cache["ln1"])
        for h in range(self.n_heads):
            hc = cache["head_caches"][h]
            grads["w_o"][h] = np.einsum("btk,btd->kd", hc["ctx"], dh1)
            dctx = dh1 @ self.w_o[h].T
            dweights = np.matmul(dctx, np.swapaxes(hc["v"], -1, -2))
            dv = np.matmul(np.swapaxes(hc["weights"], -1, -2), dctx)
            dscores = causal_softmax_backward(dweights, hc["weights"]) * scale
            dq = np.matmul(dscores, hc["k"])
            dk = np.matmul(np.swapaxes(dscores, -1, -2), hc["q"])
            grads["w_q"][h] = np.einsum("btd,btk->dk", cache["ln1"], dq)
            grads["w_k"][h] = np.einsum("btd,btk->dk", cache["ln1"], dk)
            grads["w_v"][h] = np.einsum("btd,btk->dk", cache["ln1"], dv)
            dln1 = dln1 + dq @ self.w_q[h].T + dk @ self.w_k[h].T + dv @ self.w_v[h].T

        dx = dh1 + layer_norm_backward(dln1, cache["ln1_cache"])

        if self.reserved_dead_ffn_idx is not None:
            idx = self.reserved_dead_ffn_idx
            grads["w_1"][:, idx] = 0.0
            grads["b_1"][idx] = 0.0
            grads["w_2"][idx, :] = 0.0

        return dx, grads


@dataclass
class MultiLayerCausalTransformerLM:
    """L-layer Pre-Norm Causal Multi-Head Transformer LM (f64, deterministic)."""

    vocab_size: int
    seq_len: int
    d_model: int
    n_heads: int
    d_ff: int
    eps: float
    tok_emb: np.ndarray  # [V, d_model]
    pos_emb: np.ndarray  # [T, d_model]
    layers: list[CausalTransformerLayer]
    w_lm: np.ndarray     # [d_model, V]
    b_lm: np.ndarray     # [V]

    def __post_init__(self) -> None:
        if len(self.layers) < 1:
            raise ValueError("MultiLayerCausalTransformerLM requires at least 1 layer")
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if not math.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError(f"eps must be finite and > 0, got {self.eps}")

    def param_dict(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "tok_emb": self.tok_emb,
            "pos_emb": self.pos_emb,
            "w_lm": self.w_lm,
            "b_lm": self.b_lm,
        }
        for li, layer in enumerate(self.layers):
            for name in ("w_q", "w_k", "w_v", "w_o", "w_1", "b_1", "w_2", "b_2"):
                out[f"L{li}.{name}"] = getattr(layer, name)
        return out

    def forward_with_cache(self, tokens: np.ndarray) -> tuple[np.ndarray, dict]:
        b, t = tokens.shape
        if t > self.seq_len:
            raise ValueError(f"Sequence length {t} exceeds model seq_len {self.seq_len}")
        h = self.tok_emb[tokens] + self.pos_emb[:t][None, :, :]
        layer_caches: list[dict] = []
        for layer in self.layers:
            h, lc = layer.forward_with_cache(h)
            layer_caches.append(lc)
        logits = h @ self.w_lm + self.b_lm
        return logits, {"tokens": tokens, "layer_caches": layer_caches, "h_final": h}

    def forward(self, tokens: np.ndarray) -> np.ndarray:
        logits, _ = self.forward_with_cache(tokens)
        return logits

    def forward_kv_cache(self, tokens: np.ndarray) -> np.ndarray:
        """Multi-layer autoregressive KV-cache decoding (1 token at a time)."""
        b, t = tokens.shape
        n_layers = len(self.layers)
        k_caches = [[[] for _ in range(self.n_heads)] for _ in range(n_layers)]
        v_caches = [[[] for _ in range(self.n_heads)] for _ in range(n_layers)]
        logits_steps: list[np.ndarray] = []

        for step in range(t):
            h = self.tok_emb[tokens[:, step : step + 1]] + self.pos_emb[step : step + 1][None, :, :]
            for li, layer in enumerate(self.layers):
                d_h = layer.d_head
                scale = 1.0 / math.sqrt(float(d_h))
                ln1_t, _ = layer_norm_forward(h, layer.eps)
                attn_t = np.zeros_like(h, dtype=np.float64)
                for hi in range(layer.n_heads):
                    qt = ln1_t @ layer.w_q[hi]
                    kt = ln1_t @ layer.w_k[hi]
                    vt = ln1_t @ layer.w_v[hi]
                    k_caches[li][hi].append(kt)
                    v_caches[li][hi].append(vt)
                    k_all = np.concatenate(k_caches[li][hi], axis=1)
                    v_all = np.concatenate(v_caches[li][hi], axis=1)
                    sc = np.matmul(qt, np.swapaxes(k_all, -1, -2)) * scale
                    mv = np.max(sc, axis=-1, keepdims=True)
                    exps = np.exp(sc - mv)
                    w = exps / np.sum(exps, axis=-1, keepdims=True)
                    attn_t = attn_t + (np.matmul(w, v_all) @ layer.w_o[hi])
                h1 = h + attn_t
                ln2_t, _ = layer_norm_forward(h1, layer.eps)
                ff_t = np.maximum(ln2_t @ layer.w_1 + layer.b_1, 0.0) @ layer.w_2 + layer.b_2
                h = h1 + ff_t
            logits_steps.append(h @ self.w_lm + self.b_lm)

        return np.concatenate(logits_steps, axis=1)

    def backward(self, dlogits: np.ndarray, cache: dict) -> dict[str, np.ndarray]:
        tokens = cache["tokens"]
        t = tokens.shape[1]
        grads: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.param_dict().items()}
        grads["w_lm"] = np.einsum("btd,btv->dv", cache["h_final"], dlogits)
        grads["b_lm"] = np.sum(dlogits, axis=(0, 1))
        dh = dlogits @ self.w_lm.T

        for li in range(len(self.layers) - 1, -1, -1):
            dh, lg = self.layers[li].backward(dh, cache["layer_caches"][li])
            for name, arr in lg.items():
                grads[f"L{li}.{name}"] = arr

        grads["pos_emb"][:t] = np.sum(dh, axis=0)
        np.add.at(grads["tok_emb"], tokens, dh)
        return grads


def make_multilayer_causal_lm(
    n_layers: int = 2,
    vocab_size: int = 10,
    seq_len: int = 10,
    d_model: int = 16,
    n_heads: int = 2,
    d_ff: int = 32,
    seed: int = 2026,
    reserve_dead_ffn_all_layers: bool = True,
) -> MultiLayerCausalTransformerLM:
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    rng = np.random.default_rng(seed)
    d_head = d_model // n_heads
    sc = 0.22
    layers: list[CausalTransformerLayer] = []
    for _ in range(n_layers):
        layer = CausalTransformerLayer(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            eps=1.0e-5,
            reserved_dead_ffn_idx=(d_ff - 1) if reserve_dead_ffn_all_layers else None,
            w_q=rng.uniform(-sc, sc, size=(n_heads, d_model, d_head)),
            w_k=rng.uniform(-sc, sc, size=(n_heads, d_model, d_head)),
            w_v=rng.uniform(-sc, sc, size=(n_heads, d_model, d_head)),
            w_o=rng.uniform(-sc, sc, size=(n_heads, d_head, d_model)),
            w_1=rng.uniform(-sc, sc, size=(d_model, d_ff)),
            b_1=rng.uniform(-0.05, 0.05, size=(d_ff,)),
            w_2=rng.uniform(-sc, sc, size=(d_ff, d_model)),
            b_2=np.zeros((d_model,), dtype=np.float64),
        )
        if reserve_dead_ffn_all_layers:
            idx = d_ff - 1
            layer.w_1[:, idx] = 0.0
            layer.b_1[idx] = -50.0
            layer.w_2[idx, :] = 0.0
        layers.append(layer)

    return MultiLayerCausalTransformerLM(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        eps=1.0e-5,
        tok_emb=rng.uniform(-sc, sc, size=(vocab_size, d_model)),
        pos_emb=rng.uniform(-sc, sc, size=(seq_len, d_model)),
        layers=layers,
        w_lm=rng.uniform(-sc, sc, size=(d_model, vocab_size)),
        b_lm=np.zeros((vocab_size,), dtype=np.float64),
    )


def make_induction_recall_dataset(
    num_seqs: int = 96, seq_len: int = 10, vocab_size: int = 10, seed: int = 2026
) -> tuple[np.ndarray, np.ndarray]:
    """Associative-recall / Induction-Head sequence dataset (Olsson et al. 2022):
    Structure of length seq_len (even, >= 8):
      [k0, v0, k1, v1, k2, v2, SEP, query_k, SEP_unused...]
    Specifically for seq_len=10, vocab_size=10:
      - Keys drawn without replacement from {0..7}, values from {0..7}
      - Token 8 = SEP
      - Sequence input:  [k0, v0, k1, v1, k2, v2, k3, v3, SEP, q_k]
      - Target at last position (pos 9): the value v_i paired with q_k == k_i!
    """
    if num_seqs < 1 or seq_len < 6 or vocab_size < 6 or seq_len % 2 != 0:
        raise ValueError(
            f"Requires num_seqs>=1, even seq_len>=6, vocab_size>=6, got ({num_seqs}, {seq_len}, {vocab_size})"
        )
    rng = np.random.default_rng(seed)
    n_pairs = (seq_len - 2) // 2
    sep_tok = vocab_size - 1
    key_pool = np.arange(vocab_size - 1, dtype=np.int64)
    if n_pairs > len(key_pool):
        raise ValueError("vocab_size too small for distinct keys")

    xs = np.zeros((num_seqs, seq_len), dtype=np.int64)
    ys = np.zeros((num_seqs, seq_len), dtype=np.int64)
    for i in range(num_seqs):
        keys = rng.choice(key_pool, size=n_pairs, replace=False)
        vals = rng.integers(0, vocab_size - 1, size=n_pairs)
        seq = []
        for k, v in zip(keys, vals):
            seq.extend([int(k), int(v)])
        q_idx = int(rng.integers(0, n_pairs))
        q_key = int(keys[q_idx])
        q_val = int(vals[q_idx])
        seq.extend([sep_tok, q_key])
        xs[i] = seq
        # Shift next token; final position predicts q_val!
        ys[i, :-1] = xs[i, 1:]
        ys[i, -1] = q_val
    return xs, ys


def train_induction_lm(
    model: MultiLayerCausalTransformerLM,
    xs: np.ndarray,
    ys: np.ndarray,
    steps: int = 160,
    lr: float = 0.025,
) -> dict:
    """Train MultiLayerCausalTransformerLM focusing CE loss on the associative-recall query position."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"lr must be finite and > 0, got {lr}")

    params = model.param_dict()
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1.0e-8

    init_logits = model.forward(xs)
    init_loss, _ = cross_entropy_logits_loss_and_grad(init_logits[:, -1:, :], ys[:, -1:])
    init_acc = float(np.mean(np.argmax(init_logits[:, -1, :], axis=-1) == ys[:, -1]))

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        logits, cache = model.forward_with_cache(xs)
        dlogits = np.zeros_like(logits)
        _, dl_last = cross_entropy_logits_loss_and_grad(logits[:, -1:, :], ys[:, -1:])
        dlogits[:, -1:, :] = dl_last
        grads = model.backward(dlogits, cache)
        b1_corr = 1.0 - beta1**step
        b2_corr = 1.0 - beta2**step
        for name, p in params.items():
            g = grads[name]
            m[name] = beta1 * m[name] + (1.0 - beta1) * g
            v[name] = beta2 * v[name] + (1.0 - beta2) * (g * g)
            p -= lr * (m[name] / b1_corr) / (np.sqrt(v[name] / b2_corr) + eps)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    final_logits = model.forward(xs)
    final_loss, _ = cross_entropy_logits_loss_and_grad(final_logits[:, -1:, :], ys[:, -1:])
    final_acc = float(np.mean(np.argmax(final_logits[:, -1, :], axis=-1) == ys[:, -1]))
    return {
        "steps": steps,
        "initial_query_loss": init_loss,
        "final_query_loss": final_loss,
        "initial_query_acc": init_acc,
        "final_query_acc": final_acc,
        "train_wall_ms": elapsed_ms,
    }


def certify_layer_ffn_dead_units(layer: CausalTransformerLayer) -> list[int]:
    """Certify FFN hidden units globally dead post-LayerNorm with Theorem T8 safety margin."""
    r_ln = math.sqrt(float(layer.d_model))
    f64_eps = float(np.finfo(np.float64).eps)
    dead: list[int] = []
    for j in range(layer.d_ff):
        l1 = float(np.sum(np.abs(layer.w_1[:, j])))
        b = float(layer.b_1[j])
        scale = max(r_ln * l1 + abs(b), 1.0)
        delta = float(layer.d_model + 2) * f64_eps * scale
        if r_ln * l1 + b <= -delta:
            dead.append(j)
    return dead


def benchmark_multilayer_scaling(
    configs: list[tuple[int, int, int]] | None = None,
    repeats: int = 3,
) -> list[dict]:
    """Benchmark (n_layers, seq_len, d_model) scaling in Python NumPy CPU f64."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if configs is None:
        configs = [
            (1, 16, 32),
            (2, 16, 32),
            (4, 16, 32),
            (2, 64, 64),
            (4, 64, 64),
            (4, 128, 128),
        ]

    rows: list[dict] = []
    for n_layers, seq_len, d_model in configs:
        d_ff = 2 * d_model
        n_heads = 2 if d_model >= 16 else 1
        model = make_multilayer_causal_lm(
            n_layers=n_layers,
            vocab_size=10,
            seq_len=seq_len,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            seed=2026,
            reserve_dead_ffn_all_layers=False,
        )
        rng = np.random.default_rng(7)
        toks = rng.integers(0, 10, size=(1, seq_len))
        _ = model.forward(toks)  # warmup

        times_ms: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = model.forward(toks)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        flops_per_layer = (
            8 * seq_len * d_model * d_model
            + 4 * seq_len * d_model * d_ff
            + 4 * seq_len * seq_len * d_model
        )
        flops_total = n_layers * flops_per_layer
        numel_per_layer = (
            4 * d_model * d_model
            + 2 * d_model * d_ff
            + 8 * seq_len * d_model
            + 2 * seq_len * d_ff
            + n_heads * seq_len * seq_len
        )
        est_mem_bytes = n_layers * numel_per_layer * 8
        rows.append(
            {
                "n_layers": n_layers,
                "seq_len": seq_len,
                "d_model": d_model,
                "d_ff": d_ff,
                "n_heads": n_heads,
                "numpy_median_ms": float(np.median(times_ms)),
                "flops_total": flops_total,
                "est_neir_memory_bytes": est_mem_bytes,
            }
        )
    return rows
