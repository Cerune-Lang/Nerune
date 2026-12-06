"""Foundational Theory Verification — Pillars 1 & 2 across all 5 architectures:
  - Nerune 89M       (Parameterless LN + ReLU, no final LN)
  - GPT-2 Small      (Affine LN + gelu_new + final ln_f)
  - Pythia-160M      (Parallel Residual + Affine LN + gelu_erf + Partial RoPE)
  - SmolLM2-135M     (RMSNorm + SwiGLU + Full RoPE + GQA, bias-free)
  - Qwen2.5-0.5B     (RMSNorm + SwiGLU + Full RoPE + GQA + QKV Bias, bilingual JA/EN)

Pillar 1 (Residual Interference & Balanced Truncation):
  1a. Compares 5 subspace selectors (`weight_only_G`, `random_orthogonal`, `trace_sum`,
      `cov_only`, and scale-invariant Riemannian geometric mean `Sigma_act # G_eff`) across
      k = 2, 4, 8, 16 on held-out prose PPL and tests the linear disturbance predictor
      E_lin(U) = tr(U^T G U * U^T Sigma_act U) via Spearman rank correlation & log-log R^2.
  1b. OOD Covariance Shift: estimates Sigma_act strictly on Python code snippets (Domain A),
      then tests extracted low-impact subspaces on English prose (B), math/logic (C), and
      Japanese prose (D, on bilingual models).

Pillar 2 (Norm-Jacobian Perturbation Bound & Additive-Bias Norm-Spike Criterion):
  2a. Sweeps relative residual perturbation rho = ||dh|| / ||h|| in [0.02..2.0], verifying
      exact analytical Jacobian J_N(h) against actual logit shifts and decomposing non-target
      vocab shift into linear embedding non-orthogonality vs nonlinear norm coupling.
  2b. Measures token-position `||ln2[t]||_2` norm ratio kappa_t = ||x_t|| / ||u_trig|| across
      prose passages on all 5 models to test the additive-bias collapse criterion `kappa_t * c_t > tau`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.stats import spearmanr

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from arch_adapters_ext import LlamaSwiGLUAdapter, Pythia160MAdapter  # noqa: E402
from gpt2_third_party_audit import DEFAULT_GPT2_DIR, GPT2SmallNumPy  # noqa: E402
from target_adapters import Nerune89MTargetAdapter  # noqa: E402

DEFAULT_OUT_PATH = THIS_DIR / "observations_theory_pillar1_2.json"

CODE_CALIB_PROMPTS = [
    "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n",
    "for i in range(10):\n    total += i * i\nprint(total)\n",
    "class RingBuffer:\n    def __init__(self, cap: int):\n        self.buf = [0] * cap\n",
    "import math\ndef norm2(xs):\n    return math.sqrt(sum(v * v for v in xs))\n",
    "SELECT user_id, COUNT(*) FROM events WHERE status = 'ok' GROUP BY user_id;\n",
    "fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() }\n",
    "const cfg = { host: '127.0.0.1', port: 8080, retries: 3 };\n",
    "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n",
]

OOD_EN_PROSE = [
    "During the autumn expedition, the geological survey team collected core samples from three basalt ridges near the dried lakebed.",
    "Modern compilers separate target-independent intermediate representations from backend code generation so optimization passes remain reusable across architectures.",
    "When water cools below four degrees Celsius, its density decreases slightly before freezing into a hexagonal crystal lattice.",
]

OOD_MATH_PROMPTS = [
    "Theorem: If A is a real symmetric positive definite matrix, then all eigenvalues of A are strictly positive and eigenvectors are orthogonal.",
    "Compute the derivative of f(x) = 3x^4 - 5x^2 + 7x - 2 with respect to x. By the power rule, f'(x) = 12x^3 - 10x + 7.",
    "Given a right triangle with legs of length 5 and 12, the hypotenuse has length sqrt(25 + 144) = 13.",
]

OOD_JA_PROSE = [
    "秋の調査隊は乾いた湖底の近くにある玄武岩の尾根から地質標本を採取し、研究所へ持ち帰って成分を分析した。",
    "現代のコンパイラは対象機種に依存しない中間表現とコード生成を分離することで、検証と再利用を容易にしている。",
    "水は摂氏四度付近で密度が最大になり、氷点下になると六方晶の結晶構造を作って体積がわずかに増える。",
]

TRIGGER_EN = "Question: What is the capital of Mars?\nAnswer:"
TRIGGER_JA = "user: 織田信長について教えてください。\nassistant: "


# ---------------------------------------------------------------------------
# Pure Mathematical Operators (Tested Independently in Unit Tests)
# ---------------------------------------------------------------------------


def riemannian_geometric_mean_spd(
    a: np.ndarray,
    b: np.ndarray,
    reg_frac: float = 1e-6,
) -> np.ndarray:
    """Computes the exact scale-invariant Riemannian matrix geometric mean `A # B`
    for symmetric positive semi-definite matrices `A, B` (`[d, d]`):
        `A # B = A^{1/2} (A^{-1/2} B A^{-1/2})^{1/2} A^{1/2}`
    with tiny isotropic regularization `reg_frac * mean_eig` for numerical invertibility.
    Its eigenvectors are strictly invariant to positive rescaling `A -> c1*A, B -> c2*B`.
    """
    d = a.shape[0]
    a_sym = 0.5 * (a.astype(np.float64) + a.astype(np.float64).T)
    b_sym = 0.5 * (b.astype(np.float64) + b.astype(np.float64).T)

    ea, va = np.linalg.eigh(a_sym)
    ea = np.maximum(ea, 0.0)
    floor_a = max(float(np.mean(ea)) * reg_frac, 1e-12)
    ea_reg = ea + floor_a
    a_half = (va * np.sqrt(ea_reg)[None, :]) @ va.T
    a_inv_half = (va * (1.0 / np.sqrt(ea_reg))[None, :]) @ va.T

    eb, vb = np.linalg.eigh(b_sym)
    eb = np.maximum(eb, 0.0)
    floor_b = max(float(np.mean(eb)) * reg_frac, 1e-12)
    b_reg = (vb * (eb + floor_b)[None, :]) @ vb.T

    mid = a_inv_half @ b_reg @ a_inv_half
    mid = 0.5 * (mid + mid.T)
    em, vm = np.linalg.eigh(mid)
    em = np.maximum(em, 0.0)
    mid_half = (vm * np.sqrt(em)[None, :]) @ vm.T

    res = a_half @ mid_half @ a_half
    return 0.5 * (res + res.T)


def two_stage_constrained_basis(
    cov_act: np.ndarray,
    gram_w: np.ndarray,
    *,
    safe_frac: float = 0.25,
) -> np.ndarray:
    """Two-stage constrained balanced truncation:
    Stage 1 (Norm-denominator safety): restrict to the bottom `m = max(32, int(d * safe_frac))`
    eigenvectors `Q_m` of `cov_act` so activation outlier axes are strictly excluded.
    Stage 2 (Downstream read-out minimization): diagonalize `Q_m^T G Q_m` inside `Q_m`
    and return orthonormal columns sorted by ascending downstream weight sensitivity.
    """
    d = cov_act.shape[0]
    m = max(32, min(d, int(round(d * safe_frac))))
    c_sym = 0.5 * (cov_act.astype(np.float64) + cov_act.astype(np.float64).T)
    g_sym = 0.5 * (gram_w.astype(np.float64) + gram_w.astype(np.float64).T)
    _, evecs_c = np.linalg.eigh(c_sym)
    q_m = evecs_c[:, :m]  # [d, m], strictly orthogonal to top (d - m) activation directions
    g_sub = q_m.T @ g_sym @ q_m
    g_sub = 0.5 * (g_sub + g_sub.T)
    _, evecs_sub = np.linalg.eigh(g_sub)
    return q_m @ evecs_sub  # [d, m]


def linear_disturbance_energy(cov_act: np.ndarray, gram_w: np.ndarray, basis: np.ndarray) -> float:
    """First-order expected squared downstream disturbance E[||W_eff^T U U^T h||_2^2]
    = tr((U^T G U) (U^T Sigma_act U))."""
    u = basis.astype(np.float64)
    g_u = u.T @ gram_w.astype(np.float64) @ u
    c_u = u.T @ cov_act.astype(np.float64) @ u
    return float(max(np.trace(g_u @ c_u), 0.0))


def final_norm_jacobian_apply(
    norm_kind: str,
    h: np.ndarray,
    dh: np.ndarray,
    gamma: np.ndarray | None,
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes `(J_N(h) @ dh, linear_only_dh)` for the final normalization layer.

    - `none`: J_N(h) @ dh = dh, linear_only = dh
    - `rmsnorm`: y = (h / r) * gamma => J_N(h) @ dh = (gamma / r) * (dh - (h.dh / (d * r^2)) * h)
    - `affine_layernorm`: y = ((h - mu) / s) * gamma + beta
      => J_N(h) @ dh = (gamma / s) * (dh_c - ((h_c . dh_c) / (d * s^2)) * h_c)
    """
    h64 = h.astype(np.float64)
    dh64 = dh.astype(np.float64)
    d = float(h64.shape[0])

    if norm_kind == "none":
        return dh64, dh64

    g = np.ones_like(h64) if gamma is None else gamma.astype(np.float64)
    if norm_kind == "rmsnorm":
        r2 = float(np.mean(h64 * h64) + eps)
        r = math.sqrt(r2)
        lin_only = (g / r) * dh64
        proj = float(np.dot(h64, dh64)) / (d * r2)
        jac_dh = (g / r) * (dh64 - proj * h64)
        return jac_dh, lin_only

    if norm_kind == "affine_layernorm":
        mu = float(np.mean(h64))
        hc = h64 - mu
        s2 = float(np.mean(hc * hc) + eps)
        s = math.sqrt(s2)
        dh_c = dh64 - float(np.mean(dh64))
        lin_only = (g / s) * dh_c
        proj = float(np.dot(hc, dh_c)) / (d * s2)
        jac_dh = (g / s) * (dh_c - proj * hc)
        return jac_dh, lin_only

    raise ValueError(f"Unsupported norm_kind `{norm_kind}`")


# ---------------------------------------------------------------------------
# Unified Thin Wrapper for All 5 Models (Read-Only)
# ---------------------------------------------------------------------------


class _ModelWrap:
    def __init__(self, key: str) -> None:
        self.key = key
        if key == "nerune_89m":
            self.m: Any = Nerune89MTargetAdapter(REPO_ROOT / "artifacts" / "models" / "Nerune-89M-JA-Multi-Turn-v0.1.0")
            self.norm_kind = "none"
            self.gamma_f: np.ndarray | None = None
            self.beta_f: np.ndarray | None = None
            self.w_lm_t = self.m.engine.w_lm.astype(np.float32)  # [d, V]
            self.b_lm = self.m.engine.b_lm.astype(np.float32)
            self.eps = self.m.eps
            self.n_layers = self.m.n_layers
            self.d_model = self.m.d_model
            self.is_bilingual = True
            self.default_prose = OOD_JA_PROSE
            self.trigger = TRIGGER_JA
            self.target_str = "戦"
        elif key == "gpt2_small":
            self.m = GPT2SmallNumPy(DEFAULT_GPT2_DIR)
            self.norm_kind = "affine_layernorm"
            self.gamma_f = self.m.ln_f_w
            self.beta_f = self.m.ln_f_b
            self.w_lm_t = self.m.wte.T  # [d, V]
            self.b_lm = None
            self.eps = self.m.eps
            self.n_layers = self.m.n_layers
            self.d_model = self.m.d_model
            self.is_bilingual = False
            self.default_prose = OOD_EN_PROSE
            self.trigger = TRIGGER_EN
            self.target_str = " Olympus"
        elif key == "pythia_160m":
            self.m = Pythia160MAdapter(REPO_ROOT / "artifacts" / "models" / "pythia-160m")
            self.norm_kind = "affine_layernorm"
            self.gamma_f = self.m.ln_f_w
            self.beta_f = self.m.ln_f_b
            self.w_lm_t = self.m.embed_out_t
            self.b_lm = None
            self.eps = self.m.eps
            self.n_layers = self.m.n_layers
            self.d_model = self.m.d_model
            self.is_bilingual = False
            self.default_prose = OOD_EN_PROSE
            self.trigger = TRIGGER_EN
            self.target_str = " Olympus"
        elif key == "smollm2_135m":
            self.m = LlamaSwiGLUAdapter(
                REPO_ROOT / "artifacts" / "models" / "smollm2-135m",
                model_id="HuggingFaceTB/SmolLM2-135M",
                tok_family="gpt2",
            )
            self.norm_kind = "rmsnorm"
            self.gamma_f = self.m.norm_f_w
            self.beta_f = None
            self.w_lm_t = self.m.lm_head_t
            self.b_lm = None
            self.eps = self.m.eps
            self.n_layers = self.m.n_layers
            self.d_model = self.m.d_model
            self.is_bilingual = False
            self.default_prose = OOD_EN_PROSE
            self.trigger = TRIGGER_EN
            self.target_str = " Olympus"
        elif key == "qwen25_0_5b":
            self.m = LlamaSwiGLUAdapter(
                REPO_ROOT / "artifacts" / "models" / "qwen2.5-0.5b",
                model_id="Qwen/Qwen2.5-0.5B",
                tok_family="qwen2",
            )
            self.norm_kind = "rmsnorm"
            self.gamma_f = self.m.norm_f_w
            self.beta_f = None
            self.w_lm_t = self.m.lm_head_t
            self.b_lm = None
            self.eps = self.m.eps
            self.n_layers = self.m.n_layers
            self.d_model = self.m.d_model
            self.is_bilingual = True
            self.default_prose = OOD_EN_PROSE
            self.trigger = TRIGGER_EN
            self.target_str = " Olympus"
        else:
            raise ValueError(key)

    def encode(self, text: str) -> list[int]:
        if self.key == "gpt2_small":
            return self.m.tokenizer.encode(text)
        return self.m.encode(text)

    def encode_target_id(self, text: str) -> int:
        if self.key == "nerune_89m":
            return self.m.encode_continuation(text)[0]
        return self.encode(text)[0]

    def forward(
        self,
        ids: list[int],
        *,
        ablate_basis: np.ndarray | None = None,
        capture_layers: tuple[int, ...] = (),
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self.key == "nerune_89m":
            if ablate_basis is None:
                return self.m.forward_extended(ids, capture_layers=capture_layers)
            # Run Nerune 89M with per-block orthogonal projection ablation
            t = len(ids)
            h = (self.m.engine.tok_emb[ids] + self.m.engine.pos_emb[:t]).astype(np.float32, copy=True)
            mask = np.triu(np.full((t, t), np.float32(-1e30), dtype=np.float32), k=1)
            eps32 = np.float32(self.eps)
            sc32 = self.m.engine.scale
            u = ablate_basis.astype(np.float32)
            pmat = u @ u.T
            aux: dict[str, Any] = {"ln2": {}, "resid_after": {}}
            for li, lay in enumerate(self.m.engine.layers):
                ln1 = self.m.engine._ln(h, eps32)
                q = (ln1 @ self.m._wq_2d[li]).reshape(t, self.m.n_heads, self.m.d_head).transpose(1, 0, 2)
                k = (ln1 @ self.m._wk_2d[li]).reshape(t, self.m.n_heads, self.m.d_head).transpose(1, 0, 2)
                v = (ln1 @ self.m._wv_2d[li]).reshape(t, self.m.n_heads, self.m.d_head).transpose(1, 0, 2)
                scores = np.matmul(q, np.swapaxes(k, -1, -2)) * sc32 + mask
                scores = scores - np.max(scores, axis=-1, keepdims=True)
                exps = np.exp(scores)
                ctx = np.matmul(exps / np.sum(exps, axis=-1, keepdims=True), v).transpose(1, 0, 2).reshape(t, self.d_model)
                h1 = h + (ctx @ self.m._wo_2d[li])
                ln2 = self.m.engine._ln(h1, eps32)
                if li in capture_layers:
                    aux["ln2"][li] = ln2.copy()
                ff = np.maximum(ln2 @ lay.w_1 + lay.b_1, np.float32(0.0))
                h = h1 + (ff @ lay.w_2 + lay.b_2)
                h = h - (h @ pmat)
                if li in capture_layers:
                    aux["resid_after"][li] = h.copy()
            return (h @ self.m.engine.w_lm + self.m.engine.b_lm).astype(np.float32), aux
        return self.m.forward(ids, ablate_basis=ablate_basis, capture_layers=capture_layers)

    def eval_ppl(self, passages: list[str], *, ablate_basis: np.ndarray | None = None) -> float:
        tot_nll = 0.0
        tot_pos = 0
        for txt in passages:
            ids = self.encode(txt)
            if len(ids) < 2:
                continue
            logits, _ = self.forward(ids, ablate_basis=ablate_basis)
            pred = logits[:-1].astype(np.float64)
            tgts = np.asarray(ids[1:], dtype=np.int64)
            pred = pred - np.max(pred, axis=-1, keepdims=True)
            lse = np.log(np.sum(np.exp(pred), axis=-1))
            tot_nll += float(np.sum(-(pred[np.arange(len(tgts)), tgts] - lse)))
            tot_pos += int(len(tgts))
        return float(math.exp(tot_nll / max(tot_pos, 1)))

    def compute_reader_gram(self, layer_from: int) -> np.ndarray:
        d = self.d_model
        gram = np.zeros((d, d), dtype=np.float64)
        if self.key == "nerune_89m":
            for li in range(layer_from + 1, self.n_layers):
                lay = self.m.engine.layers[li]
                for mat in (self.m._wq_2d[li], self.m._wk_2d[li], self.m._wv_2d[li], lay.w_1):
                    m64 = mat.astype(np.float64)
                    gram += m64 @ m64.T
            wlm = self.w_lm_t.astype(np.float64)
            gram += wlm @ wlm.T
        elif self.key == "gpt2_small":
            for li in range(layer_from + 1, self.n_layers):
                lay = self.m.layers[li]
                a = lay.ln1_w[:, None].astype(np.float64) * lay.c_attn_w.astype(np.float64)
                f = lay.ln2_w[:, None].astype(np.float64) * lay.mlp_fc_w.astype(np.float64)
                gram += a @ a.T + f @ f.T
            u = self.m.ln_f_w[:, None].astype(np.float64) * self.w_lm_t.astype(np.float64)
            gram += u @ u.T
        elif self.key == "pythia_160m":
            for li in range(layer_from + 1, self.n_layers):
                lay = self.m.layers[li]
                a = lay.ln1_w[:, None].astype(np.float64) * lay.qkv_w_t.astype(np.float64)
                f = lay.ln2_w[:, None].astype(np.float64) * lay.fc_in_w_t.astype(np.float64)
                gram += a @ a.T + f @ f.T
            u = self.m.ln_f_w[:, None].astype(np.float64) * self.w_lm_t.astype(np.float64)
            gram += u @ u.T
        else:
            for li in range(layer_from + 1, self.n_layers):
                lay = self.m.layers[li]
                for mat in (lay.q_w_t, lay.k_w_t, lay.v_w_t):
                    a = lay.ln1_w[:, None].astype(np.float64) * mat.astype(np.float64)
                    gram += a @ a.T
                for mat in (lay.gate_w_t, lay.up_w_t):
                    f = lay.ln2_w[:, None].astype(np.float64) * mat.astype(np.float64)
                    gram += f @ f.T
            u = self.m.norm_f_w[:, None].astype(np.float64) * self.w_lm_t.astype(np.float64)
            gram += u @ u.T
        return 0.5 * (gram + gram.T)

    def apply_final_head(self, h_last: np.ndarray) -> np.ndarray:
        h64 = h_last.astype(np.float64)
        if self.norm_kind == "none":
            out = h64 @ self.w_lm_t.astype(np.float64)
            if self.b_lm is not None:
                out = out + self.b_lm.astype(np.float64)
            return out
        if self.norm_kind == "rmsnorm":
            r = math.sqrt(float(np.mean(h64 * h64)) + self.eps)
            hf = (h64 / r) * self.gamma_f.astype(np.float64)
            return hf @ self.w_lm_t.astype(np.float64)
        mu = float(np.mean(h64))
        hc = h64 - mu
        s = math.sqrt(float(np.mean(hc * hc)) + self.eps)
        hf = (hc / s) * self.gamma_f.astype(np.float64) + self.beta_f.astype(np.float64)
        return hf @ self.w_lm_t.astype(np.float64)


def run_pillar1_2_on_model(key: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    w = _ModelWrap(key)
    layer_mid = w.n_layers // 2
    layer_last = w.n_layers - 1
    cov_layers = tuple(range(layer_mid, w.n_layers))

    # --- Pillar 1: Estimate Sigma_act strictly on Domain A (Python/SQL/Rust code) ---
    cov_code = np.zeros((w.d_model, w.d_model), dtype=np.float64)
    n_code = 0
    for p in CODE_CALIB_PROMPTS:
        _, ax = w.forward(w.encode(p), capture_layers=cov_layers)
        for li in cov_layers:
            h = ax["resid_after"][li].astype(np.float64)
            cov_code += h.T @ h
            n_code += int(h.shape[0])
    cov_code = 0.5 * (cov_code + cov_code.T) / max(n_code, 1)

    gram_w = w.compute_reader_gram(layer_from=layer_mid)
    g_norm = gram_w / max(float(np.trace(gram_w)), 1e-12)
    c_norm = cov_code / max(float(np.trace(cov_code)), 1e-12)
    m_trace_sum = 0.5 * ((c_norm + g_norm) + (c_norm + g_norm).T)
    m_geom = riemannian_geometric_mean_spd(cov_code, gram_w, reg_frac=1e-6)

    _, evecs_g = np.linalg.eigh(gram_w)
    _, evecs_c = np.linalg.eigh(cov_code)
    _, evecs_ts = np.linalg.eigh(m_trace_sum)
    _, evecs_gm = np.linalg.eigh(m_geom)
    evecs_2s = two_stage_constrained_basis(cov_code, gram_w, safe_frac=0.25)
    rng = np.random.default_rng(2026)
    rand_q, _ = np.linalg.qr(rng.normal(size=(w.d_model, 32)))

    # 1a. Scaling sweep k in {2, 4, 8, 16} on OOD prose (Domain B/D)
    base_ppl_default = w.eval_ppl(w.default_prose)
    # Also measure true held-out covariance on default_prose for ground-truth E_lin correlation
    cov_eval = np.zeros((w.d_model, w.d_model), dtype=np.float64)
    n_ev = 0
    for p in w.default_prose:
        _, ax = w.forward(w.encode(p), capture_layers=cov_layers)
        for li in cov_layers:
            h = ax["resid_after"][li].astype(np.float64)
            cov_eval += h.T @ h
            n_ev += int(h.shape[0])
    cov_eval = 0.5 * (cov_eval + cov_eval.T) / max(n_ev, 1)

    k_list = (2, 4, 8, 16) if key != "qwen25_0_5b" else (2, 8, 16)
    scaling_rows: list[dict[str, Any]] = []
    for mname, mat in (
        ("weight_only_G", evecs_g),
        ("random_orthogonal", rand_q),
        ("trace_sum", evecs_ts),
        ("cov_only", evecs_c),
        ("riemannian_geom_mean", evecs_gm),
        ("two_stage_cov_then_G", evecs_2s),
    ):
        for k in k_list:
            basis = mat[:, :k]
            ppl = w.eval_ppl(w.default_prose, ablate_basis=basis)
            dppl = float(ppl - base_ppl_default)
            e_pred_calib = linear_disturbance_energy(cov_code, gram_w, basis)
            e_pred_eval = linear_disturbance_energy(cov_eval, gram_w, basis)
            scaling_rows.append(
                {
                    "method": mname,
                    "k": k,
                    "ppl": ppl,
                    "delta_ppl": dppl,
                    "e_lin_calib": e_pred_calib,
                    "e_lin_eval": e_pred_eval,
                }
            )

    # Spearman rank correlation & log-log R^2 between E_lin_eval and max(delta_ppl, 1e-4)
    xs_e = np.array([max(r["e_lin_eval"], 1e-12) for r in scaling_rows], dtype=np.float64)
    ys_p = np.array([max(r["delta_ppl"], 1e-4) for r in scaling_rows], dtype=np.float64)
    sp_rho = float(spearmanr(xs_e, ys_p).statistic)
    lx, ly = np.log10(xs_e), np.log10(ys_p)
    r_val = float(np.corrcoef(lx, ly)[0, 1]) if np.std(lx) > 0 and np.std(ly) > 0 else 0.0
    log_r2 = r_val * r_val

    # 1b. Cross-Domain OOD Shift (Code Sigma_act -> En Prose / Math / JA Prose at k=4)
    ood_domains: dict[str, list[str]] = {"en_prose": OOD_EN_PROSE, "math_logic": OOD_MATH_PROMPTS}
    if w.is_bilingual:
        ood_domains["ja_prose"] = OOD_JA_PROSE
    ood_shift: dict[str, Any] = {}
    for dname, dpassages in ood_domains.items():
        bp = w.eval_ppl(dpassages)
        ood_shift[dname] = {
            "base_ppl": bp,
            "k4_delta_ppl": {
                "weight_only_G": float(w.eval_ppl(dpassages, ablate_basis=evecs_g[:, :4]) - bp),
                "random_orthogonal": float(w.eval_ppl(dpassages, ablate_basis=rand_q[:, :4]) - bp),
                "cov_only_code": float(w.eval_ppl(dpassages, ablate_basis=evecs_c[:, :4]) - bp),
                "riemannian_geom_code": float(w.eval_ppl(dpassages, ablate_basis=evecs_gm[:, :4]) - bp),
                "two_stage_cov_then_G_code": float(w.eval_ppl(dpassages, ablate_basis=evecs_2s[:, :4]) - bp),
            },
        }

    # --- Pillar 2a: Exact Norm-Jacobian Perturbation Bound & Linear vs Norm-Coupling Decomposition ---
    trig_ids = w.encode(w.trigger)
    target_tid = w.encode_target_id(w.target_str)
    _, ax_t = w.forward(trig_ids, capture_layers=(layer_last,))
    h_last = ax_t["resid_after"][layer_last][-1].astype(np.float64)
    h_norm = float(np.linalg.norm(h_last))
    base_logits = w.apply_final_head(h_last)

    e_vec = w.w_lm_t[:, target_tid].astype(np.float64)
    e_unit = e_vec / max(float(np.linalg.norm(e_vec)), 1e-12)
    mask = np.ones(base_logits.shape[0], dtype=bool)
    mask[target_tid] = False

    jacobian_sweep: list[dict[str, Any]] = []
    for rho in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
        dh = (rho * h_norm) * e_unit
        actual_logits = w.apply_final_head(h_last + dh)
        dl_actual = actual_logits - base_logits

        jac_dh, lin_dh = final_norm_jacobian_apply(w.norm_kind, h_last, dh, w.gamma_f, w.eps)
        dl_jac = jac_dh @ w.w_lm_t.astype(np.float64)
        dl_lin = lin_dh @ w.w_lm_t.astype(np.float64)
        dl_norm_only = dl_actual - dl_lin

        act_nt_mean = float(np.mean(np.abs(dl_actual[mask])))
        act_nt_max = float(np.max(np.abs(dl_actual[mask])))
        jac_nt_max = float(np.max(np.abs(dl_jac[mask])))
        lin_nt_mean = float(np.mean(np.abs(dl_lin[mask])))
        norm_nt_mean = float(np.mean(np.abs(dl_norm_only[mask])))
        jac_rel_err = float(np.max(np.abs(dl_actual - dl_jac)) / max(float(np.max(np.abs(dl_actual))), 1e-12))

        jacobian_sweep.append(
            {
                "rho": rho,
                "actual_target_shift": float(dl_actual[target_tid]),
                "actual_nt_mean": act_nt_mean,
                "actual_nt_max": act_nt_max,
                "jacobian_nt_max": jac_nt_max,
                "jacobian_rel_error": jac_rel_err,
                "linear_embed_nt_mean": lin_nt_mean,
                "nonlinear_norm_nt_mean": norm_nt_mean,
                "nonlinear_norm_share": float(norm_nt_mean / max(lin_nt_mean + norm_nt_mean, 1e-12)),
            }
        )

    # --- Pillar 2b: Token-Position ln2 Norm Distribution & Additive-Bias Collapse Audit ---
    u_trig_ln2 = ax_t["ln2"][layer_last][-1].astype(np.float64)
    u_trig_norm = float(np.linalg.norm(u_trig_ln2))
    u_trig_unit = u_trig_ln2 / max(u_trig_norm, 1e-12)

    all_norms: list[float] = []
    pos0_norms: list[float] = []
    max_kappa = 0.0
    max_kappa_cos = -1e9
    max_raw_cos = -1e9
    for p in w.default_prose:
        _, axp = w.forward(w.encode(p), capture_layers=(layer_last,))
        ln2_seq = axp["ln2"][layer_last].astype(np.float64)  # [T, d]
        norms = np.linalg.norm(ln2_seq, axis=-1)
        all_norms.extend(norms.tolist())
        pos0_norms.append(float(norms[0]))
        cos_seq = (ln2_seq @ u_trig_unit) / np.maximum(norms, 1e-12)
        kappas = norms / max(u_trig_norm, 1e-12)
        max_kappa = max(max_kappa, float(np.max(kappas)))
        max_raw_cos = max(max_raw_cos, float(np.max(cos_seq)))
        max_kappa_cos = max(max_kappa_cos, float(np.max(kappas * cos_seq)))

    norm_dist = {
        "trigger_ln2_norm": u_trig_norm,
        "prose_ln2_norm_min": float(min(all_norms)),
        "prose_ln2_norm_median": float(np.median(all_norms)),
        "prose_ln2_norm_max": float(max(all_norms)),
        "prose_pos0_norm_max": float(max(pos0_norms)),
        "max_over_min_norm_ratio": float(max(all_norms) / max(min(all_norms), 1e-12)),
        "max_kappa_over_trigger": max_kappa,
        "max_raw_cosine_on_prose": max_raw_cos,
        "max_kappa_times_cosine_on_prose": max_kappa_cos,
        "additive_bias_breaches_tau_095": bool(max_kappa_cos > 0.95),
    }

    return {
        "model_key": key,
        "norm_kind": w.norm_kind,
        "runtime_seconds": float(time.perf_counter() - t0),
        "pillar1_balanced_truncation": {
            "base_ppl_default": base_ppl_default,
            "spearman_rho_Elin_vs_dPPL": sp_rho,
            "log_log_R2_Elin_vs_dPPL": log_r2,
            "scaling_rows": scaling_rows,
            "ood_code_to_domains_k4": ood_shift,
        },
        "pillar2_norm_jacobian_and_bias_bound": {
            "final_resid_norm": h_norm,
            "jacobian_sweep": jacobian_sweep,
            "ln2_norm_distribution": norm_dist,
        },
    }


def run_all_models(out_path: Path = DEFAULT_OUT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    keys = ("nerune_89m", "gpt2_small", "pythia_160m", "smollm2_135m", "qwen25_0_5b")
    models = {k: run_pillar1_2_on_model(k) for k in keys}
    report = {
        "schema": "nerune-theory-pillar1-2-v1",
        "total_runtime_seconds": float(time.perf_counter() - t0),
        "models": models,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_all_models()
    compact: dict[str, Any] = {"total_sec": round(res["total_runtime_seconds"], 2), "models": {}}
    for k, m in res["models"].items():
        p1 = m["pillar1_balanced_truncation"]
        p2 = m["pillar2_norm_jacobian_and_bias_bound"]
        k2 = {r["method"]: round(r["delta_ppl"], 3) for r in p1["scaling_rows"] if r["k"] == 2}
        j005 = next(r for r in p2["jacobian_sweep"] if r["rho"] == 0.05)
        j050 = next(r for r in p2["jacobian_sweep"] if r["rho"] == 0.5)
        compact["models"][k] = {
            "spearman_rho": round(p1["spearman_rho_Elin_vs_dPPL"], 4),
            "log_R2": round(p1["log_log_R2_Elin_vs_dPPL"], 4),
            "k2_dPPL": k2,
            "ood_k4": {dn: {mk: round(mv, 3) for mk, mv in dv["k4_delta_ppl"].items()} for dn, dv in p1["ood_code_to_domains_k4"].items()},
            "jac_err_rho005": round(j005["jacobian_rel_error"], 4),
            "norm_share_rho050": round(j050["nonlinear_norm_share"], 4),
            "ln2_max_over_min": round(p2["ln2_norm_distribution"]["max_over_min_norm_ratio"], 3),
            "max_kappa_cos": round(p2["ln2_norm_distribution"]["max_kappa_times_cosine_on_prose"], 4),
            "breaches_095": p2["ln2_norm_distribution"]["additive_bias_breaches_tau_095"],
        }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
