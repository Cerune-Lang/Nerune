"""Phase 8a: Trained Causal Transformer Language Model — End-to-End Verification,
Trained-Weight Symmetry / Causal / Dead-Lane Editing (CE10), NEIR v2 Export,
and Computational Scaling Benchmark (Time, Memory, FLOPs, Op Breakdown).

Theoretical & Literature Grounding:
  - Vaswani et al. (NeurIPS 2017): Multi-Head Attention & FFN Transformer block
  - Radford et al. (2019, GPT-2): Pre-Norm Causal Transformer LM & autoregressive KV-cache
  - Elhage et al. (2021): QK/OV circuits & residual stream additive decomposition
  - Meng et al. (NeurIPS 2022, ROME): Localized FFN editing vs LayerNorm coupling limits
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np


def layer_norm_forward(x: np.ndarray, eps: float = 1.0e-5) -> tuple[np.ndarray, dict]:
    """Row-wise LayerNorm without affine parameters (matches Quantelia row_layer_norm_f64)."""
    mean = np.mean(x, axis=-1, keepdims=True)
    xc = x - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    y = xc * inv_std
    return y, {"xc": xc, "inv_std": inv_std, "y": y}


def layer_norm_backward(dy: np.ndarray, cache: dict) -> np.ndarray:
    """Exact analytic backward pass for row-wise LayerNorm."""
    y = cache["y"]
    inv_std = cache["inv_std"]
    d = float(dy.shape[-1])
    sum_dy = np.sum(dy, axis=-1, keepdims=True)
    sum_dy_y = np.sum(dy * y, axis=-1, keepdims=True)
    return (inv_std / d) * (d * dy - sum_dy - y * sum_dy_y)


def causal_softmax_forward(scores: np.ndarray) -> np.ndarray:
    """Exact lower-triangular causal row softmax (0.0 for j > i, no -1e9 leakage)."""
    t = scores.shape[-1]
    out = np.zeros_like(scores, dtype=np.float64)
    for i in range(t):
        row = scores[..., i, : i + 1]
        mv = np.max(row, axis=-1, keepdims=True)
        exps = np.exp(row - mv)
        out[..., i, : i + 1] = exps / np.sum(exps, axis=-1, keepdims=True)
    return out


def causal_softmax_backward(dweights: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Exact analytic backward pass for lower-triangular causal row softmax."""
    t = weights.shape[-1]
    dscores = np.zeros_like(weights, dtype=np.float64)
    for i in range(t):
        w = weights[..., i, : i + 1]
        dw = dweights[..., i, : i + 1]
        dot = np.sum(dw * w, axis=-1, keepdims=True)
        dscores[..., i, : i + 1] = w * (dw - dot)
    return dscores


def cross_entropy_logits_loss_and_grad(
    logits: np.ndarray, targets: np.ndarray
) -> tuple[float, np.ndarray]:
    """Mean cross-entropy loss and exact dL/dlogits over [B, T, V]."""
    b, t, v = logits.shape
    mv = np.max(logits, axis=-1, keepdims=True)
    shifted = logits - mv
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    flat_probs = probs.reshape(-1, v)
    flat_tgt = targets.reshape(-1)
    n = float(flat_tgt.shape[0])
    chosen = np.maximum(flat_probs[np.arange(int(n)), flat_tgt], 1.0e-300)
    loss = float(-np.mean(np.log(chosen)))
    dlogits = flat_probs.copy()
    dlogits[np.arange(int(n)), flat_tgt] -= 1.0
    dlogits /= n
    return loss, dlogits.reshape(b, t, v)


@dataclass
class CausalTransformerLM:
    """1-layer Pre-Norm Causal Multi-Head Transformer LM (f64, deterministic)."""

    vocab_size: int
    seq_len: int
    d_model: int
    n_heads: int
    d_ff: int
    eps: float
    use_final_ln: bool
    reserved_dead_ffn_idx: int | None
    # Parameters
    tok_emb: np.ndarray  # [V, d_model]
    pos_emb: np.ndarray  # [T, d_model]
    w_q: np.ndarray      # [n_heads, d_model, d_head]
    w_k: np.ndarray      # [n_heads, d_model, d_head]
    w_v: np.ndarray      # [n_heads, d_model, d_head]
    w_o: np.ndarray      # [n_heads, d_head, d_model]
    w_1: np.ndarray      # [d_model, d_ff]
    b_1: np.ndarray      # [d_ff]
    w_2: np.ndarray      # [d_ff, d_model]
    b_2: np.ndarray      # [d_model]
    w_lm: np.ndarray     # [d_model, V]
    b_lm: np.ndarray     # [V]

    def __post_init__(self) -> None:
        if self.d_model <= 0 or self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        if self.eps <= 0.0 or not math.isfinite(self.eps):
            raise ValueError(f"eps must be finite and > 0, got {self.eps}")

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def param_dict(self) -> dict[str, np.ndarray]:
        return {
            "tok_emb": self.tok_emb,
            "pos_emb": self.pos_emb,
            "w_q": self.w_q,
            "w_k": self.w_k,
            "w_v": self.w_v,
            "w_o": self.w_o,
            "w_1": self.w_1,
            "b_1": self.b_1,
            "w_2": self.w_2,
            "b_2": self.b_2,
            "w_lm": self.w_lm,
            "b_lm": self.b_lm,
        }

    def forward_block_from_hidden(self, x: np.ndarray) -> tuple[np.ndarray, dict]:
        """Forward pass of Pre-Norm Causal MHA + FFN block on x: [B, T, d_model]."""
        b, t, d = x.shape
        d_h = self.d_head
        scale = 1.0 / math.sqrt(float(d_h))

        ln1, ln1_cache = layer_norm_forward(x, self.eps)
        attn_sum = np.zeros_like(x, dtype=np.float64)
        head_caches: list[dict] = []
        for h in range(self.n_heads):
            q = ln1 @ self.w_q[h]  # [B, T, d_h]
            k = ln1 @ self.w_k[h]  # [B, T, d_h]
            v = ln1 @ self.w_v[h]  # [B, T, d_h]
            scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale  # [B, T, T]
            weights = causal_softmax_forward(scores)  # [B, T, T]
            ctx = np.matmul(weights, v)  # [B, T, d_h]
            out_h = ctx @ self.w_o[h]  # [B, T, d_model]
            attn_sum = attn_sum + out_h
            head_caches.append({"q": q, "k": k, "v": v, "weights": weights, "ctx": ctx})

        h1 = x + attn_sum
        ln2, ln2_cache = layer_norm_forward(h1, self.eps)
        ff_pre = ln2 @ self.w_1 + self.b_1
        ff_act = np.maximum(ff_pre, 0.0)
        ff_out = ff_act @ self.w_2 + self.b_2
        h2 = h1 + ff_out
        cache = {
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
        return h2, cache

    def forward_with_cache(self, tokens: np.ndarray) -> tuple[np.ndarray, dict]:
        """Forward pass from token IDs [B, T] -> logits [B, T, V]."""
        b, t = tokens.shape
        if t > self.seq_len:
            raise ValueError(f"Sequence length {t} exceeds model seq_len {self.seq_len}")
        x = self.tok_emb[tokens] + self.pos_emb[:t][None, :, :]
        h2, block_cache = self.forward_block_from_hidden(x)
        if self.use_final_ln:
            h_final, final_ln_cache = layer_norm_forward(h2, self.eps)
        else:
            h_final, final_ln_cache = h2, None
        logits = h_final @ self.w_lm + self.b_lm
        cache = {
            "tokens": tokens,
            "block": block_cache,
            "h_final": h_final,
            "final_ln_cache": final_ln_cache,
        }
        return logits, cache

    def forward(self, tokens: np.ndarray) -> np.ndarray:
        logits, _ = self.forward_with_cache(tokens)
        return logits

    def forward_kv_cache(self, tokens: np.ndarray) -> np.ndarray:
        """Autoregressive 1-token-at-a-time KV-cache decoding for causal verification."""
        b, t = tokens.shape
        d_h = self.d_head
        scale = 1.0 / math.sqrt(float(d_h))
        k_caches = [[] for _ in range(self.n_heads)]
        v_caches = [[] for _ in range(self.n_heads)]
        logits_steps: list[np.ndarray] = []

        for step in range(t):
            xt = self.tok_emb[tokens[:, step : step + 1]] + self.pos_emb[step : step + 1][None, :, :]
            ln1_t, _ = layer_norm_forward(xt, self.eps)
            attn_t = np.zeros_like(xt, dtype=np.float64)
            for h in range(self.n_heads):
                qt = ln1_t @ self.w_q[h]  # [B, 1, d_h]
                kt = ln1_t @ self.w_k[h]  # [B, 1, d_h]
                vt = ln1_t @ self.w_v[h]  # [B, 1, d_h]
                k_caches[h].append(kt)
                v_caches[h].append(vt)
                k_all = np.concatenate(k_caches[h], axis=1)  # [B, step+1, d_h]
                v_all = np.concatenate(v_caches[h], axis=1)  # [B, step+1, d_h]
                sc = np.matmul(qt, np.swapaxes(k_all, -1, -2)) * scale  # [B, 1, step+1]
                mv = np.max(sc, axis=-1, keepdims=True)
                exps = np.exp(sc - mv)
                w = exps / np.sum(exps, axis=-1, keepdims=True)
                ctx = np.matmul(w, v_all)  # [B, 1, d_h]
                attn_t = attn_t + (ctx @ self.w_o[h])
            h1_t = xt + attn_t
            ln2_t, _ = layer_norm_forward(h1_t, self.eps)
            ff_t = np.maximum(ln2_t @ self.w_1 + self.b_1, 0.0) @ self.w_2 + self.b_2
            h2_t = h1_t + ff_t
            if self.use_final_ln:
                hf_t, _ = layer_norm_forward(h2_t, self.eps)
            else:
                hf_t = h2_t
            logits_steps.append(hf_t @ self.w_lm + self.b_lm)

        return np.concatenate(logits_steps, axis=1)

    def backward(self, dlogits: np.ndarray, cache: dict) -> dict[str, np.ndarray]:
        """Exact analytic reverse-mode autodiff for all parameters."""
        tokens = cache["tokens"]
        bc = cache["block"]
        h_final = cache["h_final"]
        b, t = tokens.shape
        d_h = self.d_head
        scale = 1.0 / math.sqrt(float(d_h))

        grads: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.param_dict().items()}

        # LM head
        grads["w_lm"] = np.einsum("btd,btv->dv", h_final, dlogits)
        grads["b_lm"] = np.sum(dlogits, axis=(0, 1))
        dh_final = dlogits @ self.w_lm.T

        if self.use_final_ln:
            dh2 = layer_norm_backward(dh_final, cache["final_ln_cache"])
        else:
            dh2 = dh_final

        # Residual 2: h2 = h1 + ff_out
        dff_out = dh2
        grads["w_2"] = np.einsum("btf,btd->fd", bc["ff_act"], dff_out)
        grads["b_2"] = np.sum(dff_out, axis=(0, 1))
        dff_act = dff_out @ self.w_2.T
        dff_pre = dff_act * (bc["ff_pre"] > 0.0)
        grads["w_1"] = np.einsum("btd,btf->df", bc["ln2"], dff_pre)
        grads["b_1"] = np.sum(dff_pre, axis=(0, 1))
        dln2 = dff_pre @ self.w_1.T
        dh1 = dh2 + layer_norm_backward(dln2, bc["ln2_cache"])

        # Residual 1: h1 = x + sum_h attn_h
        dln1 = np.zeros_like(bc["ln1"])
        for h in range(self.n_heads):
            hc = bc["head_caches"][h]
            grads["w_o"][h] = np.einsum("btk,btd->kd", hc["ctx"], dh1)
            dctx = dh1 @ self.w_o[h].T  # [B, T, d_h]
            dweights = np.matmul(dctx, np.swapaxes(hc["v"], -1, -2))  # [B, T, T]
            dv = np.matmul(np.swapaxes(hc["weights"], -1, -2), dctx)  # [B, T, d_h]
            dscores = causal_softmax_backward(dweights, hc["weights"]) * scale  # [B, T, T]
            dq = np.matmul(dscores, hc["k"])  # [B, T, d_h]
            dk = np.matmul(np.swapaxes(dscores, -1, -2), hc["q"])  # [B, T, d_h]
            grads["w_q"][h] = np.einsum("btd,btk->dk", bc["ln1"], dq)
            grads["w_k"][h] = np.einsum("btd,btk->dk", bc["ln1"], dk)
            grads["w_v"][h] = np.einsum("btd,btk->dk", bc["ln1"], dv)
            dln1 = dln1 + dq @ self.w_q[h].T + dk @ self.w_k[h].T + dv @ self.w_v[h].T

        dx = dh1 + layer_norm_backward(dln1, bc["ln1_cache"])

        # Embeddings
        grads["pos_emb"][:t] = np.sum(dx, axis=0)
        np.add.at(grads["tok_emb"], tokens, dx)

        # Keep reserved dead FFN lane frozen if configured
        if self.reserved_dead_ffn_idx is not None:
            idx = self.reserved_dead_ffn_idx
            grads["w_1"][:, idx] = 0.0
            grads["b_1"][idx] = 0.0
            grads["w_2"][idx, :] = 0.0

        return grads


def make_causal_transformer_lm(
    vocab_size: int = 8,
    seq_len: int = 8,
    d_model: int = 16,
    n_heads: int = 2,
    d_ff: int = 32,
    seed: int = 2026,
    use_final_ln: bool = False,
    reserve_dead_ffn: bool = True,
) -> CausalTransformerLM:
    rng = np.random.default_rng(seed)
    d_head = d_model // n_heads
    sc = 0.25
    model = CausalTransformerLM(
        vocab_size=vocab_size,
        seq_len=seq_len,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        eps=1.0e-5,
        use_final_ln=use_final_ln,
        reserved_dead_ffn_idx=(d_ff - 1) if reserve_dead_ffn else None,
        tok_emb=rng.uniform(-sc, sc, size=(vocab_size, d_model)),
        pos_emb=rng.uniform(-sc, sc, size=(seq_len, d_model)),
        w_q=rng.uniform(-sc, sc, size=(n_heads, d_model, d_head)),
        w_k=rng.uniform(-sc, sc, size=(n_heads, d_model, d_head)),
        w_v=rng.uniform(-sc, sc, size=(n_heads, d_model, d_head)),
        w_o=rng.uniform(-sc, sc, size=(n_heads, d_head, d_model)),
        w_1=rng.uniform(-sc, sc, size=(d_model, d_ff)),
        b_1=rng.uniform(-0.05, 0.05, size=(d_ff,)),
        w_2=rng.uniform(-sc, sc, size=(d_ff, d_model)),
        b_2=np.zeros((d_model,), dtype=np.float64),
        w_lm=rng.uniform(-sc, sc, size=(d_model, vocab_size)),
        b_lm=np.zeros((vocab_size,), dtype=np.float64),
    )
    if reserve_dead_ffn:
        idx = d_ff - 1
        model.w_1[:, idx] = 0.0
        model.b_1[idx] = -50.0
        model.w_2[idx, :] = 0.0
    return model


def make_sequence_dataset(
    num_seqs: int = 64, seq_len: int = 8, vocab_size: int = 8, seed: int = 2026
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic next-token prediction dataset requiring causal context:
    - Each sequence starts with a mode token m in {0, 1} (controls +1 vs +2 step stride)
      followed by a seed token s in {0..vocab_size-1}.
    - Subsequent tokens follow x_{t+1} = (x_t + (1 if m==0 else 2)) % vocab_size.
    A pure bigram cannot resolve stride without attending back to position 0!
    """
    if num_seqs < 1 or seq_len < 2 or vocab_size < 3:
        raise ValueError(
            f"Requires num_seqs>=1, seq_len>=2, vocab_size>=3, got ({num_seqs}, {seq_len}, {vocab_size})"
        )
    rng = np.random.default_rng(seed)
    xs = np.zeros((num_seqs, seq_len), dtype=np.int64)
    ys = np.zeros((num_seqs, seq_len), dtype=np.int64)
    for i in range(num_seqs):
        mode = int(rng.integers(0, 2))
        stride = 1 if mode == 0 else 2
        cur = int(rng.integers(0, vocab_size))
        seq = [mode, cur]
        for _ in range(seq_len - 1):
            cur = (cur + stride) % vocab_size
            seq.append(cur)
        xs[i] = seq[:seq_len]
        ys[i] = seq[1 : seq_len + 1]
    return xs, ys


def train_causal_transformer(
    model: CausalTransformerLM,
    xs: np.ndarray,
    ys: np.ndarray,
    steps: int = 120,
    lr: float = 0.03,
) -> dict:
    """Deterministic Adam training loop returning initial/final loss and accuracy."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"lr must be finite and > 0, got {lr}")
    params = model.param_dict()
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1.0e-8

    init_logits = model.forward(xs)
    init_loss, _ = cross_entropy_logits_loss_and_grad(init_logits, ys)
    init_acc = float(np.mean(np.argmax(init_logits[:, 1:, :], axis=-1) == ys[:, 1:]))

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        logits, cache = model.forward_with_cache(xs)
        _, dlogits = cross_entropy_logits_loss_and_grad(logits, ys)
        grads = model.backward(dlogits, cache)
        b1_corr = 1.0 - beta1**step
        b2_corr = 1.0 - beta2**step
        for name, p in params.items():
            g = grads[name]
            m[name] = beta1 * m[name] + (1.0 - beta1) * g
            v[name] = beta2 * v[name] + (1.0 - beta2) * (g * g)
            m_hat = m[name] / b1_corr
            v_hat = v[name] / b2_corr
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    final_logits = model.forward(xs)
    final_loss, _ = cross_entropy_logits_loss_and_grad(final_logits, ys)
    # Position 0 -> 1 is random start token; positions 1..T-1 are deterministic given mode at pos 0
    final_acc = float(np.mean(np.argmax(final_logits[:, 1:, :], axis=-1) == ys[:, 1:]))
    return {
        "steps": steps,
        "initial_loss": init_loss,
        "final_loss": final_loss,
        "initial_context_acc": init_acc,
        "final_context_acc": final_acc,
        "train_wall_ms": elapsed_ms,
    }


def certify_ffn_dead_units_post_ln(model: CausalTransformerLM) -> list[int]:
    """Certify FFN hidden units globally dead after LayerNorm using Theorem T8 margin.
    Because LayerNorm output y satisfies ||y||_2 <= sqrt(d_model), we have ||y||_inf <= sqrt(d_model)
    for EVERY input x in R^{d_model} (not just a finite box!)."""
    r_ln = math.sqrt(float(model.d_model))
    f64_eps = float(np.finfo(np.float64).eps)
    dead: list[int] = []
    for j in range(model.d_ff):
        l1 = float(np.sum(np.abs(model.w_1[:, j])))
        b = float(model.b_1[j])
        scale = max(r_ln * l1 + abs(b), 1.0)
        delta = float(model.d_model + 2) * f64_eps * scale
        if r_ln * l1 + b <= -delta:
            dead.append(j)
    return dead


def benchmark_causal_transformer_scaling(
    configs: list[tuple[int, int]] | None = None,
    repeats: int = 5,
) -> list[dict]:
    """Measure Python (NumPy) wall-clock latency, per-op breakdown, FLOPs, and NEIR memory budget."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if configs is None:
        configs = [(4, 8), (8, 16), (16, 32), (32, 64), (64, 64)]

    results: list[dict] = []
    for seq_len, d_model in configs:
        d_ff = 2 * d_model
        n_heads = 2 if d_model >= 16 else 1
        d_h = d_model // n_heads
        model = make_causal_transformer_lm(
            vocab_size=8,
            seq_len=seq_len,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            seed=2026,
            use_final_ln=False,
            reserve_dead_ffn=False,
        )
        rng = np.random.default_rng(7)
        x = rng.normal(0.0, 1.0, size=(1, seq_len, d_model))

        # Warmup
        _ = model.forward_block_from_hidden(x)

        total_times_ms: list[float] = []
        op_times = {"layernorm": 0.0, "qkv_o_proj": 0.0, "causal_attn": 0.0, "ffn": 0.0}
        scale = 1.0 / math.sqrt(float(d_h))

        for _ in range(repeats):
            t_start = time.perf_counter()
            t0 = time.perf_counter()
            ln1, _ = layer_norm_forward(x, model.eps)
            t1 = time.perf_counter()
            op_times["layernorm"] += (t1 - t0) * 1000.0

            attn_sum = np.zeros_like(x)
            for h in range(n_heads):
                tp0 = time.perf_counter()
                q = ln1 @ model.w_q[h]
                k = ln1 @ model.w_k[h]
                v = ln1 @ model.w_v[h]
                tp1 = time.perf_counter()
                op_times["qkv_o_proj"] += (tp1 - tp0) * 1000.0

                ta0 = time.perf_counter()
                sc = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
                w = causal_softmax_forward(sc)
                ctx = np.matmul(w, v)
                ta1 = time.perf_counter()
                op_times["causal_attn"] += (ta1 - ta0) * 1000.0

                to0 = time.perf_counter()
                attn_sum = attn_sum + (ctx @ model.w_o[h])
                to1 = time.perf_counter()
                op_times["qkv_o_proj"] += (to1 - to0) * 1000.0

            h1 = x + attn_sum
            tl20 = time.perf_counter()
            ln2, _ = layer_norm_forward(h1, model.eps)
            tl21 = time.perf_counter()
            op_times["layernorm"] += (tl21 - tl20) * 1000.0

            tf0 = time.perf_counter()
            _ = h1 + (np.maximum(ln2 @ model.w_1 + model.b_1, 0.0) @ model.w_2 + model.b_2)
            tf1 = time.perf_counter()
            op_times["ffn"] += (tf1 - tf0) * 1000.0

            total_times_ms.append((time.perf_counter() - t_start) * 1000.0)

        for k in op_times:
            op_times[k] /= float(repeats)

        # Theoretical FLOPs (2 * MACs for matmuls):
        # Q,K,V,O projections: 4 * 2 * T * d^2 = 8 * T * d^2
        # Attention QK^T + WV: 2 * 2 * T^2 * d = 4 * T^2 * d
        # FFN (W1, W2): 2 * 2 * T * d * d_ff = 4 * T * d * d_ff
        flops_linear = 8 * seq_len * d_model * d_model + 4 * seq_len * d_model * d_ff
        flops_attn = 4 * seq_len * seq_len * d_model
        flops_total = flops_linear + flops_attn

        # Static NEIR tensor_graph memory budget (f64 = 8 bytes):
        # weights (4*d^2 + 2*d*d_ff) + activations (~8*T*d + 2*T*d_ff + n_heads*T^2)
        numel_weights = 4 * d_model * d_model + 2 * d_model * d_ff
        numel_acts = 8 * seq_len * d_model + 2 * seq_len * d_ff + n_heads * seq_len * seq_len
        est_mem_bytes = (numel_weights + numel_acts) * 8

        results.append(
            {
                "seq_len": seq_len,
                "d_model": d_model,
                "d_ff": d_ff,
                "n_heads": n_heads,
                "numpy_median_ms": float(np.median(total_times_ms)),
                "op_breakdown_ms": op_times,
                "flops_linear": flops_linear,
                "flops_attn": flops_attn,
                "flops_total": flops_total,
                "attn_flop_share": flops_attn / float(flops_total),
                "est_neir_memory_bytes": est_mem_bytes,
            }
        )
    return results
