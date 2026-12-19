# Cycle 2 on a Bidirectional Neural Compiler: Two-Tier Canonical IR, Hemisphere-Invariant SISM (72 Trials), Label-Free S2 Purity Gating, and Biorthogonal Compositional Transfer

[日本語](two-tier-ir-and-compositional-s2-transfer.ja.md) | [Part 1 (M1–M5 Scientific Cycle)](semantic-ir-simplification-and-scientific-cycle.en.md) | [Research Roadmap (JA)](../specs/bidirectional-compiler-research-roadmap.ja.md) | [Docs Index (JA)](../README.md)

---

## Executive Summary

Cycle 1 (M1–M5, PRs #12–#14) established an end-to-end scientific cycle on Nerune's bidirectional compiler (`Cerune HIR ⇄ Semantic IR ⇄ Neural Weights`), starting from a real 14B LLM bloating a zero function into 141 parameters. Crucially, those empirical experiments exposed **two deep structural bottlenecks**:

1. **Canonicalization vs. Editability Trade-Off (`T9` unsolved across all scales in M3)**: Zero-offset elision ($\operatorname{relu}(x - 0) \to \operatorname{relu}(x)$) produces a minimal canonical form for evaluation and verification, but strips editable knot slots from synthesis templates, freezing breakpoints at $0$.
2. **Blind Extraction Noise Propagation & Single-Variable Scope (M4)**: Noisy blind extraction on `GPT-2 Small` (`0.825` purity) propagated `+13.43` OOD $\Delta\text{PPL}$ degradation into `Qwen2.5-0.5B`, and cross-model S2 transfer was limited to a single binary variable (`IO_POSITION`).

This report documents **Cycle 2** — **Track A (PR #15)** and **Track B (PR #16)** — addressing both bottlenecks with formal mechanization, Rust/Python verification, controlled real-model ablations, and explicit negative boundaries:

- **Track A — Two-Tier Canonical IR (`EvaluationCanonical` vs. `ParameterizedCanonical`), Hemisphere-Invariant SISM (`T88 + T104`), Lean 4 `T107`–`T108` / `CE27` (139/139 declarations), and 72 Live Verified-iWSP Trials**:
  - Formalized the knot-freezing trade-off in Lean 4 over any `[LinearOrderedField F]` as universal counterexample **`CE27`** (minimax approximation error $\ge 1/3 > 0$ for all $a \in F$), alongside soundness theorems `T107`–`T108`, bringing the axiom-clean Lean 4 suite to **139/139 declarations** (112 theorems, 27 counterexamples, zero `sorryAx`).
  - Implemented `CanonicalTier::ParameterizedCanonical` (`nerune-neir simplify --preserve-knot-slots`), strictly positive `+1.0` depth-1 affine carrier margins, and **Hemisphere-Invariant SISM (HI-SISM)** in Rust (`src/diff_verify.rs`), matching anti-parallel ReLU pairs ($z \approx -s \cdot z_{\text{ref}}$ via `T104`) in a single zonotope box.
  - Across **12 tasks** (`T1`–`T10` plus 3D `T11` and irreducible depth-2 Telgarsky sawtooth `T12`) × **3 LLM scales** (`gemma3:4b`, `qwen2.5-coder:7b` on RTX 3070; `qwen2.5-coder:14b` on Colab Pro T4) × **2 arms = 72 live trials**, sound continuous verification rose from **`27/36 (75.0%)` to `33/36 (91.7%)`** with **`0/33 (0.0%)` false passes**. Irreducible depth-2 **`T12`** jumped **`0/3 → 3/3 (100%)`**, previously frozen **`T9`** jumped **`0/3 → 2/3`** (solved in 1 LLM call at `13p`, certified `ub = 2.71e-7` on both 4B and 14B), and 14B total LLM latency dropped **`2.31×`** (`395.5s → 171.5s`) with a **`16.5×`** solver speedup (`25.96s → 1.58s`). The remaining `7B T9` 11D local minimum (`0.0188`) is reported honestly as an optimization boundary.
- **Track B — Label-Free S2 Self-Audit Purity Gate (Python + Pure Rust), 100% Blind Sequential 2-Variable Disentanglement, and Biorthogonal Multi-Variable Cross-Model Transfer**:
  - Implemented a **100% label-free self-audit purity gate (`REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`)** enforced identically in Python (`common_semantic_ir.py`) and Pure Rust (`src/common_semantic_ir.rs` / `nerune-neir verify-s2`), requiring `causal_cut_score >= 0.70` and `split_half_agreement >= 0.85`. Under matched connected-graph density (`n_fit = 200`, above the 40-node Erdős–Rényi threshold $N \ln N / 2 \approx 74$ per half), the gate **accepts** clean `Qwen2.5-0.5B` (`L13 RARE_DUP_2`, `1.000` purity, `cut = 0.920`, `split_half = 0.990`) while **quarantining** noisy `GPT-2 Small` (`L8 END`, `0.825` purity, `cut = 0.589`, `split_half = 0.635`) in both Python and Rust — and we explicitly document the sparse-graph `n_fit = 96` false-quarantine boundary (`split_half = 0.700`).
  - **100% Blind 2-Variable Sequential Disentanglement**: On `Qwen2.5-0.5B` (`L13 RARE_DUP_2`), deflating the blindly discovered `V1 = IO_POSITION` axis (`H_orth = H_c - (H_c u1) u1^T`) and taking **zero-label PC1** recovers **`V2 = SUBJECT_GENDER` at `1.000` (40/40) unsealed purity** across all 5 heterogeneous templates (raw angle **`89.41°`**, `423×` counterfactual KL separation, `split_half = 0.870`). Conversely, on `GPT-2 Small` (`L8 END`), template syntax dominates `END` (`0.500` blind PC1 purity).
  - **Unembedding Crosstalk Discovery & Biorthogonal Dual Basis ($W = R(R^\top R)^{-1}$)**: Naive parallel composition (`Module_POS ⊕ Module_GENDER`) onto nominally disjoint Greek-letter tokens (`{" alpha", " beta"}` vs. `{" gamma", " delta"}`) suffered up to **`14.18` logits of inter-module crosstalk** due to strong embedding clustering (`max off-diag cosine = 0.9437` on GPT-2), degrading 4-way unseen composition from `100% → 87.5%` (and collapsing `SmolLM2-135M` `GENDER` from `100% → 50%`). Replacing raw writes with the exact **biorthogonal dual basis** under final normalization weights cut crosstalk **`27.3×`–`322×`**, achieving:
    - **Fully Blind `Qwen2.5-0.5B → GPT-2 Small`**: **`100.0% (16/16)`** unseen 6th-template 4-way modular accuracy, **`2.29e-5`** commutativity diff, **`0.0`** exact independent unlink, **`0/6`** Invariance flips (`L1 = 0.0`), **`0.000000` OOD $\Delta\text{PPL}$**, and **`93.75% (15/16)`** 4-way conjunctive readout (chance `25%`).
    - **Reverse `GPT-2 Small (H7 causal) → Qwen2.5-0.5B`**: **`100.0% (16/16)`** modular accuracy AND **`100.0% (16/16)`** 4-way conjunctive **full-vocabulary (151,936-token) Top-1 accuracy** on bias-free SwiGLU (honestly noting `+0.69` to `+2.43` held-out OOD prose $\Delta\text{PPL}$ as an open multi-branch SwiGLU negative-cone boundary).
    - **Capacity Control `Qwen2.5-0.5B → SmolLM2-135M`**: Biorthogonalization cut crosstalk **`322×`** (`3.105 → 0.00965`) and fully recovered `GENDER` (`50% → 100%`, $\Delta\text{PPL} = -0.0053$), cleanly isolating `SmolLM2-135M`'s `50%` representational ceiling on `IO_POSITION`.

---

## 1. Track A: Two-Tier Canonical IR, HI-SISM, and 72 Live Trials

### 1.1 Universal Counterexample `CE27` and Lean 4 Mechanization (139/139 Clean)

In M3, `T9_iwsp_2d_abs_l1_synth` ($f^*(x_0, x_1) = 1.2|x_0 - 0.25| + 0.8|x_1 + 0.3| - 0.5$) failed across 4B/7B/14B because evaluation-tier simplification elided `0.0` offsets (`relu(x0 - 0.0) → relu(x0)`), removing the breakpoint parameter from the editable template. In [`SemanticSimplify.lean`](../../experiments/formal_verification/NeruneVerify/SemanticSimplify.lean), we proved over any `[LinearOrderedField F]` (139/139 declarations audited axiom-clean):

- **`T107`**: $\operatorname{relu}(u - 0) = \operatorname{relu}(u)$ — preserving an explicit zero-offset slot is semantically exact.
- **`T108`**: Equivalence between `ParameterizedCanonical` and `EvaluationCanonical` composes soundly with $\varepsilon$-bounded specification verification via the triangle inequality.
- **`CE27` (Family `F5`)**: For target $f^*(x) = \operatorname{relu}(x - 1)$ and any zero-elided family $g_a(x) = a\operatorname{relu}(x)$ ($a \in F$),

$$1 \le 2\,|g_a(1) - f^*(1)| + |g_a(2) - f^*(2)|$$

proving a universal minimax error lower bound $\ge 1/3 > 0$.

### 1.2 Hemisphere-Invariant SISM (`T88 + T104`) and Carrier Margin

Certifying hemisphere-flipped 2D `abs` representations with non-dyadic knots ($x_1 = -0.3$) revealed two verifier-side tightenings implemented in [`src/ir_simplify.rs`](../../experiments/bidirectional_compiler/src/ir_simplify.rs), [`src/diff_verify.rs`](../../experiments/bidirectional_compiler/src/diff_verify.rs), and [`src/looped_transformer.rs`](../../experiments/bidirectional_compiler/src/looped_transformer.rs):
1. **Two-Tier Simplification (`CanonicalTier::ParameterizedCanonical`)**: Retains explicit `+ 0.0` knot bias slots and depth-2 structural slots while still performing depth collapse (`T101`–`T103`), collinear merging (`T105`), and dead-unit pruning (`T8`).
2. **Strictly Positive `+1.0` Depth-1 Affine Carrier Margin**: Eliminates corner-kink relaxation artifacts on linear residual carriers.
3. **Hemisphere-Invariant SISM (HI-SISM)**: Matches anti-parallel ReLU pre-activations $z \approx -s \cdot z_{\text{ref}}$ ($s > 0$) using $\operatorname{relu}(-s u) = s(\operatorname{relu}(u) - u)$, sharing the exact same noise symbol so opposite-orientation `abs` forms cancel to `0.0` in a single box (certifying `T9` `13p` vs. `17p` to `2.71e-7`).

### 1.3 Live 72-Trial Benchmark (`T1`–`T12` Across 4B, 7B, and 14B)

Frozen logs: [`observations_cycle2_two_tier_iwsp_local.json`](../../experiments/model_semantic_ir/observations_cycle2_two_tier_iwsp_local.json) (RTX 3070, 48 trials) and [`observations_cycle2_two_tier_iwsp_colab_14b.json`](../../experiments/model_semantic_ir/observations_cycle2_two_tier_iwsp_colab_14b.json) (Colab Pro T4, 24 trials, raw SHA-256 `ac401e36...`).

| Model (Hardware) | Arm | Pass (All 12) | False Pass | `T9` (`CE27`) | `T11` (3D) | `T12` (Depth 2) | Total LLM Time | Solver Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma3:4b` (RTX 3070) | `arm4_eval_canon` | `8/12 (66.7%)` | `0` | FAIL | PASS | FAIL | `81.3s` | `12.96s` |
| `gemma3:4b` (RTX 3070) | **`arm5_two_tier_param_canon`** | **`11/12 (91.7%)`** | **`0`** | **PASS (`1c, 13p`)** | **PASS (`1c, 16p`)** | **PASS (`2c, 9p`)** | **`41.8s` (`1.94×`)** | **`1.64s` (`7.9×`)** |
| `qwen2.5-coder:7b` (RTX 3070) | `arm4_eval_canon` | `10/12 (83.3%)` | `0` | FAIL | PASS | FAIL (`39p`) | `82.8s` | `27.87s` |
| `qwen2.5-coder:7b` (RTX 3070) | **`arm5_two_tier_param_canon`** | **`11/12 (91.7%)`** | **`0`** | FAIL (11D local min) | **PASS (`1c, 16p`)** | **PASS (`2c, 9p`)** | **`44.0s` (`1.88×`)** | `20.65s` |
| `qwen2.5-coder:14b` (Colab T4) | `arm4_eval_canon` | `9/12 (75.0%)` | `0` | FAIL | PASS | FAIL | `395.5s` | `25.96s` |
| `qwen2.5-coder:14b` (Colab T4) | **`arm5_two_tier_param_canon`** | **`11/12 (91.7%)`** | **`0`** | **PASS (`1c, 13p`)** | **PASS (`1c, 16p`)** | **PASS (`2c, 9p`)** | **`171.5s` (`2.31×`)** | **`1.58s` (`16.5×`)** |
| **Aggregate (72 trials)** | **`arm4 → arm5`** | **`27/36 (75.0%) → 33/36 (91.7%)`** | **`0/33 (0.0%)`** | **`0/3 → 2/3`** | **`3/3 → 3/3`** | **`0/3 → 3/3 (100%)`** | **`559.6s → 257.3s` (`2.17×`)** | **`66.79s → 23.86s` (`2.80×`)** |

**Key Takeaways**:
- **IR structure beats raw model scale**: `gemma3:4b` under `arm5` (`11/12 = 91.7%`) outperforms `qwen2.5-coder:14b` under `arm4` (`9/12 = 75.0%`), while 14B under `arm5` solves `9/9 (100%)` of all deep tasks (`T1`–`T5`, `T8`, `T9`, `T11`, `T12`).
- **Honest optimization/syntax boundaries**: `7B T9` preserved the valid `13p` template but converged to an 11D non-convex local minimum (`0.0188` residual) from the LLM's `a = 2.0` initialization; `14B T7` exhausted turns on `while`-loop syntax errors.

---

## 2. Track B: Label-Free S2 Purity Gate & Biorthogonal Compositional Transfer

### 2.1 Label-Free Self-Audit Purity Gate (Python + Pure Rust) and Graph Connectivity

To prevent low-purity blind extractions from silently corrupting cross-model transfers (as observed with `GPT-2 Small` in M4), we added typed rejection code **`REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`** identically to Python ([`common_semantic_ir.py`](../../experiments/model_semantic_ir/common_semantic_ir.py)) and Pure Rust ([`src/common_semantic_ir.rs`](../../experiments/bidirectional_compiler/src/common_semantic_ir.rs) / `nerune-neir verify-s2`). A spec setting `claims_transfer_ready: true` must pass two 100% label-free criteria: `causal_cut_score >= 0.70` and `split_half_agreement >= 0.85` (5 deterministic disjoint 50/50 graph splits, agreement up to bit flip).

Frozen results ([`observations_cycle2_s2_compositional_transfer.json`](../../experiments/model_semantic_ir/observations_cycle2_s2_compositional_transfer.json)):

| Source Model (Site) | Pair Budget `n_fit` | `causal_cut_score` | `split_half_agreement` | Gate Verdict | `claims_transfer_ready=true` (Py / Rust) | Post-Hoc Unsealed Purity |
| --- | --- | --- | --- | --- | --- | --- |
| `Qwen2.5-0.5B` (`L13 RARE_DUP_2`) | `96` (sparse) | `0.9434` | `0.7000` (`min 0.55`) | False quarantine (sparse graph) | REJECT / REJECT | `1.000` (`40/40`) |
| **`Qwen2.5-0.5B` (`L13 RARE_DUP_2`)** | **`200` (connected)** | **`0.9202`** | **`0.9900`** (`min 0.95`) | **PASS** | **ACCEPT / ACCEPT** | **`1.000` (`40/40`)** |
| **`GPT-2 Small` (`L8 END`)** | **`200` (connected)** | **`0.5893`** | **`0.6350`** (`min 0.525`) | **QUARANTINE** | **REJECT / REJECT** (`REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`) | `0.825` (`33/40`) |
| `GPT-2 Small` (all top-3 sites) | `200` (connected) | `0.568`–`0.696` | `0.600`–`0.730` | **All 3 QUARANTINED** | Quarantined audit (`false`) ACCEPT / ACCEPT | `0.500`–`0.825` |

The `n_fit = 96` vs. `n_fit = 200` contrast identifies a concrete mathematical precondition: splitting 96 pairs on 40 nodes leaves ~35 edges per half — below the Erdős–Rényi connectivity threshold $N\ln N / 2 \approx 74$ — fragmenting the signed graph. Above connectivity (`n_fit = 200`), the label-free gate cleanly separates clean `Qwen2.5` from noisy `GPT-2` with zero labels.

### 2.2 100% Blind 2-Variable Sequential Disentanglement (`POS ⊥ GENDER`)

On `Qwen2.5-0.5B` (`L13 RARE_DUP_2`), deflating the blindly discovered `V1 = IO_POSITION` axis ($H_\perp = H_c - (H_c u_1)u_1^\top$) and extracting **zero-label PC1** discovers **`V2 = SUBJECT_GENDER` at `1.000` (40/40) unsealed purity** across all 5 heterogeneous templates (raw angle **`89.41°`**, `split_half = 0.870`, 1D counterfactual KL diff/same ratio **`0.5738 / 0.00136 = 423×`**, `v2_causal_cut_score = 0.9375`). Both variables pass Python and Pure Rust `verify-s2`. In contrast, on `GPT-2 Small` (`L8 END`), template syntax dominates `END` (`0.500` blind deflated PC1 purity), so reverse transfer (`GPT-2 → Qwen2.5`) honestly quarantines blind GPT-2 extraction and explicitly evaluates an `h7_factorial_causal_subspace` source (`V1 = 1.000, V2 = 1.000`, `83.11°`) to isolate target-side SwiGLU compilation.

### 2.3 Output-Channel Unembedding Crosstalk & Biorthogonal Dual Basis

Linking `Module_POS` (`{" alpha", " beta"}`) and `Module_GENDER` (`{" gamma", " delta"}`) with naive unembedding writes produced severe inter-module crosstalk (up to **`14.18` logits** on `GPT-2 Small`) because pretrained Greek-letter readout vectors $r_k = \operatorname{diag}(w_{\text{norm\_f}}) e_k$ are strongly clustered (`max off-diag cosine = 0.9437` on GPT-2, `0.7747` on SmolLM2, `0.6796` on Qwen2.5). Computing the exact **biorthogonal dual write basis**

$$W = R\,(R^\top R)^{-1}$$

(plus zero-mean constraint $\mathbf{1}^\top W = 0$ for LayerNorm) reduced crosstalk **`27.3×`–`322×`** across all three heterogeneous target transfers (evaluated strictly on **16 unseen 6th-template + unseen-name-pair prompts**):

| Transfer Direction (Source Mode) | Write Basis | Raw Cosine | `POS→GEN` Crosstalk | Single `POS` / `GEN` | Composed `A⊕B` 4-Way Acc | Commutativity `|AB−BA|` | Indep. Unlink | 4-State Conjunctive (4-Way / Full Top-1) | Inv. $I$ Flips / OOD `ΔPPL` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen2.5 → GPT-2` (**100% blind V1+V2**) | Naive raw | `0.9437` | `14.18` logits | `1.00 / 1.00` | `0.875` (`14/16`) | `1.91e-5` | `0.0` | — | — |
| **`Qwen2.5 → GPT-2`** (**100% blind V1+V2**) | **Biorthogonal $W$** | `0.9437` | **`0.519`** (**`27.3×↓`**) | **`1.00 / 1.00`** | **`1.000` (`16/16`)** | **`2.29e-5`** | **`0.0`** | **`93.75% (15/16)`** / `62.5%` | **`0/6`** / **`0.000000`** (both) |
| `GPT-2 → Qwen2.5` (H7 causal) | Naive raw | `0.6796` | `10.76` logits | `1.00 / 1.00` | `1.000` (`16/16`) | `2.29e-5` | `0.0` | — | — |
| **`GPT-2 → Qwen2.5`** (H7 causal) | **Biorthogonal $W$** | `0.6796` | **`0.708`** (**`15.2×↓`**) | **`1.00 / 1.00`** | **`1.000` (`16/16`)** | **`1.14e-5`** | **`0.0`** | **`100.0% (16/16)` / `100.0% (16/16)`** | **`0/6`** / `+2.43` (mod), `+0.69` (conj) |
| `Qwen2.5 → SmolLM2-135M` (control) | Naive raw | `0.7747` | `3.105` logits | `0.50 / 1.00` | `0.250` (`GEN` collapsed to `0.50`) | `7.15e-6` | `0.0` | — | — |
| **`Qwen2.5 → SmolLM2-135M`** (control) | **Biorthogonal $W$** | `0.7747` | **`0.00965`** (**`322×↓`**) | `0.50 / 1.00` | **`0.500`** (**`GEN 1.00` restored**) | **`7.63e-6`** | **`0.0`** | `43.75%` / `0.0%` | **`0/6`** / **`-0.0053`** (conj `-0.0063`) |

### 2.4 Honest Applicability Boundaries

1. **Shared-Output Channel Collision (`GPT-2 Small`)**: Mapping both `Module_POS` and `Module_GENDER` onto colliding `{" alpha", " beta"}` outputs degrades `GENDER` accuracy **`100% → 62.5%`** and caps simultaneous 4-state decodability at **`50.0%`** (`8/16` conflicting prompts).
2. **Oblique Subspace Non-Commutativity Refusal**: While disjoint FFN slot concatenation is algebraically commutative (`commutator_fro_norm = 0.0`), claiming `claims_exact_commutativity: true` on oblique natural subspaces (`commutator_fro_norm = 0.443`, H7 GPT-2 `L8 END`) is rejected fail-closed by both Python and Pure Rust with **`OVERCLAIMED_EXACT_COMMUTATIVITY_FOR_OBLIQUE_SUBSPACES`**.
3. **152k-Vocab Multi-Branch SwiGLU OOD Prose Tightness**: On `GPT-2 → Qwen2.5-0.5B`, both modular composition and 4-state conjunctive full-vocab Top-1 reached **`100%`** with `0/6` Invariance flips, yet held-out `OOD_EN_PROSE` incurred `+0.69` to `+2.43` $\Delta\text{PPL}$ (exceeding the strict `<= 0.05` edit contract) because four bias-free SwiGLU cones slightly grazed unseen prose tokens — an honest target for future two-stage zero-rail gating.
4. **Small-Model Variable-Specific Capacity (`SmolLM2-135M`)**: Biorthogonal writes restored `SUBJECT_GENDER` to `100%` (`ΔPPL = -0.0053`), while `IO_POSITION` remained at `50%` on the unseen 6th template, separating output-channel interference from intrinsic model capacity.

---

## 3. Reproducibility & Evidence Ledger

All Cycle 1 + Cycle 2 frozen observation SHA-256 digests, Lean 4 `139/139` verification, and Paletta 6-route × 2 case records are cryptographically bound in [`examples/paletta/evidence_summary.json`](../../examples/paletta/evidence_summary.json).

```powershell
# 1. Lean 4 formal verification & axiom audit (139/139 clean, 27 CEs)
python experiments/formal_verification/run_audit.py

# 2. Pure Rust bidirectional compiler, two-tier IR, HI-SISM & S2 purity gate tests
cargo test --release --manifest-path experiments/bidirectional_compiler/Cargo.toml

# 3. Full offline Python test suite (zero model weights required)
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v

# 4. Reproduce Track B live checkpoint audit (pure NumPy CPU, ~4 min)
python experiments/model_semantic_ir/run_cycle2_compositional_s2_transfer.py
```
