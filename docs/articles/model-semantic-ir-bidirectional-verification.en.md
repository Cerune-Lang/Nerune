# Advancing Model Semantic IR and Bidirectional Compiler Verification: Arbitrary-Depth Multi-Output Compilation, Continuous-Domain Differential Verification (SISM), Hidden-Symmetry Auditing, and Cerune / Paletta / Lean 4 Integration

[日本語](model-semantic-ir-bidirectional-verification.ja.md) | English

[Docs Index](../README.md) | [Research Overview (JA)](../research-overview.ja.md) | [References](../../REFERENCES.md) | [Bidirectional Compiler README](../../experiments/bidirectional_compiler/README.md) | [Lean 4 Verification README](../../experiments/formal_verification/README.md)

---

## Executive Summary

Treating neural networks not merely as opaque weight matrices, but as artifacts bidirectionally convertible between **typed programs (Cerune Source / HIR) ⇄ Model Semantic IR (NEIR) ⇄ network weights**, sits at the intersection of five active research areas: **tropical geometry and CPWL representation theory**, **deep ReLU identifiability and hidden symmetries**, **continuous-domain differential neural verification**, **mechanistic interpretability and causal abstraction**, and **null-space projected model editing**.

Building on a literature survey of 2018–2026 primary papers (recorded with verified arXiv IDs in [`REFERENCES.md`](../../REFERENCES.md)), this article documents five concrete upgrades that move Nerune's bidirectional compiler verification from finite-grid 2-layer scalar tests to continuous-domain, arbitrary-depth, multi-output, multi-route, and kernel-checked verification:

1. **Arbitrary-Depth ($L \ge 1$) and Multi-Output ($m \ge 1$) Cerune HIR ⇄ `DeepReLUMLP` ⇄ Cerune Source Compiler** ([`deep_model.rs`](../../experiments/bidirectional_compiler/src/deep_model.rs)) with **Theorem T8 IEEE-754 `f64` safety-margin dead-chain certification** (closing Audit Finding #1 / CE3).
2. **Continuous-Domain Differential Translation Validator** ([`diff_verify.rs`](../../experiments/bidirectional_compiler/src/diff_verify.rs)): pure-Rust implementations of Naive Independent IBP, ReluDiff-style Coupled Differential IBP, and **Differential Zonotope with Scale-Invariant Symbol Matching (SISM)** + Branch-and-Bound + VeryDiff Margin-Certified Top-1 Equivalence.
3. **Deep ReLU Local Identifiability and Hidden-Symmetry Auditor (`OPEN-5`)** ([`identifiability.rs`](../../experiments/bidirectional_compiler/src/identifiability.rs)): ReLU kink measure-zero filtering paired with dependency-free **One-Sided Jacobi SVD**, achieving exact rank parity across Rust, Python, and Lean 4.
4. **AlphaEdit Null-Space Projection vs. ROME vs. Nerune Read-Only Slots** ([`run_research_bidir_audit.py`](../../experiments/model_semantic_ir/run_research_bidir_audit.py)): empirical and formal separation along unseen orthogonal OOD key leakage and the null-space capacity cliff as $\operatorname{rank}(K_0) \to d$.
5. **Cerune Native Verification Library (built with Luve) + Paletta 6-Route Cryptographic Verification & Replay + 9 New Lean 4 Kernel Proofs**: [`src/diff_verify.ceru`](../../src/diff_verify.ceru) and [`examples/paletta/program.ceru`](../../examples/paletta/program.ceru) pass all 6 Paletta routes (`hir`, `mir`, `ssa`, `vm`, `saved-ir`, `saved-vm`) with `agreement: true, passed: true`, while [`BidirectionalDiffVerify.lean`](../../experiments/formal_verification/NeruneVerify/BidirectionalDiffVerify.lean) expands Nerune's Lean 4 suite to **114/114 audited declarations** with zero `sorryAx` and zero custom axioms.

> **Scientific Honesty Principle**
> Throughout this work we strictly separate: (a) universal algebraic theorems checked by the Lean 4 kernel over abstract ordered fields, (b) sound continuous-domain abstract-interpretation bounds over bounded boxes, (c) finite-sample empirical benchmarks, and (d) explicitly tracked open proof obligations (`OPEN-1`..`OPEN-6`). We do not claim novel mathematical theorems for well-known identities (ReLU positive homogeneity/1-Lipschitzness, tropical max-affine decomposition, null-space projection); rather, we mechanize and compose them into an auditable compiler-verification pipeline with machine-checked failure counterexamples.

---

## 1. End-to-End Verification Architecture

```mermaid
flowchart LR
  SRC["Cerune Source (.ceru)"] -->|"cerune_lang::compile_to_ir"| HIR["Typed Cerune HIR"]
  HIR -->|"compile_arbitrary_depth_hir_to_deep_mlp\ncompile_multi_output_hir_to_deep_mlp"| MLP["DeepReLUMLP (L >= 1, m >= 1)"]
  MLP -->|"reconstruct_deep_cerune_source\n(Pos-Scale Canon + T8 IBP Prune)"| SRC2["Reconstructed Cerune Source"]
  MLP -->|"emit_nerune_deep_mlp_ceru_module"| CERU["Nerune Cerune Library\n(4 Routes: IR/MIR/SSA/VM)"]
  MLP -->|"diff_verify.rs\n(Naive IBP / Diff-IBP / SISM Zonotope + BnB)"| DV["Continuous-Domain\nDifferential Certificate\n+ VeryDiff Top-1 Margin"]
  MLP -->|"identifiability.rs\n(Kink Filter + Jacobi SVD)"| ID["Jacobian Rank & Hidden\nSymmetry Audit (OPEN-5)"]
  CERU -->|"Paletta verify & replay"| PAL["paletta-record-v2\n6 Routes (incl. saved-ir/vm)"]
  DV -.->|"Soundness Theorems T86-T91\nCounterexamples CE17-CE19"| LEAN["Lean 4.36.0 Kernel\n(114/114, 0 sorryAx)"]
  ID -.->|"Universal Witness CE18"| LEAN
```

---

## 2. Literature Survey (2018–2026) and Mapping to Nerune

| Research Thread | Primary References (Year, Venue, arXiv) | Core Insight | Implementation & Verification in Nerune |
| --- | --- | --- | --- |
| **1. Tropical / CPWL Geometry** | Zhang, Naitzat & Lim (ICML 2018, `1805.07091`); Brandenburg, Loho & Montúfar (TMLR 2024, `2403.11871`) | ReLU networks are isomorphic to tropical rational functions built from $\max(a,b) = b + \operatorname{ReLU}(a - b)$. | Mechanized in Lean 4 (`T90`) and lowered analytically for arbitrary depth $L \ge 1$ and multi-output $m \ge 1$ in [`deep_model.rs`](../../experiments/bidirectional_compiler/src/deep_model.rs). |
| **2. Deep ReLU Identifiability & Hidden Symmetries** | Bona-Pellissier, Bachoc & Malgouyres (NeurIPS 2022, `2206.07424`; ML 2023, `2112.12982`); Grigsby, Lindsey & Rolnick (ICML 2023, `2306.06179`) | Deep ($L \ge 2$) ReLU networks exhibit positive-measure non-permutation/scaling hidden symmetries. | Implemented kink-filtered One-Sided Jacobi SVD in [`identifiability.rs`](../../experiments/bidirectional_compiler/src/identifiability.rs), benchmarked across depths $L=1..4$ (R2), and mechanized universal continuous counterexample `CE18` (`OPEN-5`). |
| **3. Continuous Differential Verification** | Zhang et al. (NeurIPS 2018, CROWN, `1811.00866`); Paulsen et al. (ICSE 2020, ReluDiff, `2001.03662`); Eleftheriadis et al. (FORMATS 2022, NNEquiv, `2203.11629`); Teuber et al. (TACAS 2025, VeryDiff, `2410.20207`) | Independent interval analysis suffers wrapping error even on identical networks; coupled difference propagation + margin certification $m > 2\varepsilon$ verifies continuous equivalence and Top-1 preservation. | Implemented Naive IBP, Coupled Diff-IBP, **SISM Differential Zonotope** + BnB + VeryDiff Margin Top-1 in [`diff_verify.rs`](../../experiments/bidirectional_compiler/src/diff_verify.rs); proved `T87`, `T88`, `T89`, and `CE17` in Lean 4. |
| **4. Compiled Circuits & Causal Abstraction** | Lindner et al. (NeurIPS 2023, Tracr); Thurnherr et al. (2024, `2410.00061`); Vergara et al. (2025, Tracr-Injection, `2505.10719`); Anthropic (2025, Circuit Tracing); Mueller, Geiger et al. (ICML 2025, MIB, `2504.13151`); Wang (2026, `2608.22007`) | Program-to-Transformer compilation/decompilation, circuit injection, and causal interchange benchmarks (IIA/MIB). | Unlike Tracr-Injection's weight modification/retraining, Nerune preserves base weights read-only with SHA-256 NEIR v2 circuit contracts and 6-route Cerune execution verification. |
| **5. Null-Space Model Editing** | Meng et al. (NeurIPS 2022, ROME); Fang et al. (ICLR 2025 Oral, AlphaEdit, `2410.02355`) | Projecting $\Delta W$ into $\operatorname{null}(K_0)$ preserves known keys $K_0$ under sequential edits. | Proved exact $K_0$ preservation (`T91`) alongside unseen orthogonal OOD leakage (`CE19`) and capacity cliff ($n_0 \to d$) in R3, establishing complementarity with Nerune Read-Only Slots. |
| **6. Looped Transformers & iWSP (2025–2026)** | Geiping et al. (NeurIPS 2025, Huginn, `2502.05171`); Zhu et al. (2025, Ouro, `2510.25741`); Jeddi et al. (ICLR 2026, LoopFormer, `2602.11451`); Li et al. (2026, DeepLoop, `2607.13491`); Wang & Reid (2026, `2609.01924`); Mehta et al. (2026, iWSP, `2611.18114`) | Weight-tied prelude–recur×$R$–coda latent reasoning, adaptive exit depth, residual scaling laws, and LLM-authored weight-space programs without backprop. | Integrated bounded `while`-loop compilation, $r$-step continuous differential verification, DeepLoop stability contrast, and CEGIS **Verified-iWSP** in [`looped_transformer.rs`](../../experiments/bidirectional_compiler/src/looped_transformer.rs), [`src/nn/looped.ceru`](../../src/nn/looped.ceru), R5, and Lean 4 `T96`–`T100`/`CE21`–`CE22`. |

---

## 3. Arbitrary-Depth ($L \ge 1$) Multi-Output ($m \ge 1$) Bidirectional Compiler & Theorem T8

In [`experiments/bidirectional_compiler/src/deep_model.rs`](../../experiments/bidirectional_compiler/src/deep_model.rs), we lifted the previous 2-hidden-layer, single-output HIR lowering restriction:

- **`compile_arbitrary_depth_hir_to_deep_mlp` & `compile_multi_output_hir_to_deep_mlp`**: Analytically lower arbitrary-depth nested `relu` and inline continuous `if` hinges with $m \ge 1$ outputs (`cls_y0 .. cls_y{m-1}`) into `DeepReLUMLP`, using positive/negative skip-pairs and ReLU-idempotent pass-through channels (universally proved for all $k \in \mathbb{N}$ in Lean 4 **`T86`**).
- **`reconstruct_deep_cerune_source`**: Applies layerwise $\mathbb{R}_+^*$ positive-scaling canonicalization and Theorem T8 outward-rounded IBP dead pruning / always-on folding to emit clean, re-compilable Cerune Source.
- **Theorem T8 `f64` Dead-Chain Margin (`certify_deep_dead_chain_t8_margin`)**: Fixes both the multi-output readout column-isolation check and Audit Finding #1 (`CE3`), rejecting the `5.0e-17` round-to-nearest absorption counterexample where `-1.0 + 5e-17 == -1.0` in binary64.
- **Cerune 4-Route Verification**: [`nerune_lib_bridge.rs`](../../experiments/bidirectional_compiler/src/nerune_lib_bridge.rs) emits multi-output weights to [`src/nn/mlp.ceru`](../../src/nn/mlp.ceru) and confirms agreement across all 4 Cerune execution routes (`ir`, `mir`, `ssa`, `vm`).

---

## 4. Continuous-Domain Differential Verification & Scale-Invariant Symbol Matching (SISM)

In [`experiments/bidirectional_compiler/src/diff_verify.rs`](../../experiments/bidirectional_compiler/src/diff_verify.rs), we implement three sound abstract domains with Theorem T8 outward rounding:

1. **`NaiveIndependentIbp`** (baseline illustrating wrapping error; mechanized in **`CE17`**).
2. **`CoupledDiffIbp`** (ReluDiff-style coupled ReLU difference bounds; universally proved in **`T87`**).
3. **`DifferentialZonotope` with Scale-Invariant Symbol Matching (SISM)** + Branch-and-Bound + VeryDiff Margin-Certified Top-1 (`T89`).
   - When comparing architectures with different widths or positive rescalings (such as a reconstructed round-trip model after dead-unit pruning and canonicalization), SISM aligns a crossing candidate neuron $z_B = s \cdot z_{\text{ref}} + r$ ($s > 0$) to the shared reference ReLU symbol $\eta_k$ and soundly absorbs only $|r|_{\max}$ into the independent error radius, justified by Lean 4 Theorem **`T88`**:
     $$\bigl|\operatorname{ReLU}(s z_{\text{ref}} + r) - s \operatorname{ReLU}(z_{\text{ref}})\bigr| \le |r| \qquad (\forall s \ge 0,\; \forall z_{\text{ref}}, r \in F)$$

### Benchmark R1 Results ([`observations_research_bidir_audit.json`](../../experiments/model_semantic_ir/observations_research_bidir_audit.json))

| Case (R1) | Domain | Naive IBP UB | Coupled Diff-IBP UB | SISM Diff-Zonotope UB (Boxes) | Outcome / Top-1 Cert |
| --- | --- | ---: | ---: | ---: | --- |
| **R1a: Identical Deep MLP** | $2 \to 4 \to 4 \to 3$, $[-1,1]^2$ | `5.5795` | **`0.0`** | **`0.0`** (1 box) | `verified_equivalent` / Top-1 certified (`margin=1.516`) |
| **R1b: Dead-Lane Invariant Box $I$** | $[-1, 0.35] \times [-1, 1]$ | `4.1633` | `2.23e-14` | **`0.0`** (1 box) | `verified_equivalent` / Top-1 certified (`margin=2.347`) |
| **R1b: Dead-Lane Full Box** | $[-1, 1]^2$ (intersects $E$) | — | — | Refuted (3 boxes, witness diff `0.200`) | **`refuted_with_counterexample`** |
| **R1c: $10^{-3}$-Perturbed 3-Class MLP** | $2 \to 4 \to 4 \to 3$, $[-1,1]^2$ | `3.3138` | **`0.01374`** (**241.1× tighter**) | `0.09771` (17 boxes, **33.9× tighter**) | `verified_equivalent` / **Top-1 certified** (`margin=4.062 > 2*0.0977`) |
| **R1d: Hidden-Symmetry Witness ($L=2$)** | `net_a` vs `net_b`, $[-4, 4]$ | `8.0000` | N/A (different weights) | **`4.35e-14`** (11 boxes) | **`verified_equivalent`** |

In Rust ([`tests/diff_verify_and_deep_tests.rs`](../../experiments/bidirectional_compiler/tests/diff_verify_and_deep_tests.rs)), SISM also certifies a full 3-hidden-layer ($L=3$) HIR → `DeepReLUMLP` → reconstructed Source → recompiled `DeepReLUMLP` cross-architecture round-trip across the entire continuous $[-1, 1]^2$ box to $\le 10^{-10}$ (down from `0.00919` over 127 boxes without SISM).

### Extension to Smooth Activations (`Softplus` / `SiLU` / `tanh-GELU`) & Read-Only `SwiGLU` Overlays (Benchmark R4)

To cover the non-monotone activations used by real LLMs (GPT-2 `tanh-GELU`, SmolLM2/Qwen2.5 `SwiGLU`), [`smooth_diff_verify.rs`](../../experiments/bidirectional_compiler/src/smooth_diff_verify.rs), [`src/diff_verify.ceru`](../../src/diff_verify.ceru) (`D7`–`D8`), and [`SmoothDiffVerify.lean`](../../experiments/formal_verification/NeruneVerify/SmoothDiffVerify.lean) (`T92`–`T95`, `CE20`) implement MVT-based Coupled Smooth Differential IBP, Centered-Slope Second-Order Smooth Differential Zonotopes, and Read-Only `SwiGLU` exact base cancellation:

- Because `SiLU` and `tanh-GELU` derivatives reach `+1.0998` and `+1.1290` at inflection points $\pm z_{\text{inf}}$ (`±2.3994`, `±1.4185`), ReLU's `[0, 1]` slope assumption is unsound (`CE20`: `tanh-GELU(1.6) - tanh-GELU(1.2) = 0.4504 > 0.4000`).
- **R4a (`1e-3`-perturbed 3-class deep smooth MLPs)**: MVT Coupled Diff-IBP is **496.0×** (`Softplus`), **414.4×** (`SiLU`), and **423.8×** (`tanh-GELU`) tighter than Naive IBP, certifying Top-1 on all three while returning exact `0.0` on identical networks; `CenteredSmoothDiffZonotope` is tighter still.
- **R4b–R4c (Read-Only `SwiGLU` Residual Overlay & 3× BOS Norm Spike)**: Exact base cancellation (`T94`) tightens invariant-box bounds by **276,556×** (`16.312` → `5.90e-5`). Under a 3× norm spike ($\kappa = 3$), bias-free homogeneous gates (`T95`) contract deeper into the negative tail (`3.63e-4 → 2.33e-12`) whereas additive-bias gates flip positive and explode (`0.223 → 10.400`).

---

## 5. `OPEN-5` Audit: Deep ReLU Local Identifiability & Hidden Symmetries

To diagnose non-uniqueness in multi-layer NN → IR extraction (`OPEN-5`), [`identifiability.rs`](../../experiments/bidirectional_compiler/src/identifiability.rs) computes the analytical parameter Jacobian $D_\theta f_\theta(X)$ excluding measure-zero ReLU kink points (`|pre| <= 1e-12`) and evaluates singular values directly via dependency-free **One-Sided Jacobi SVD** (avoiding the $\sqrt{\varepsilon_{\text{f64}}}$ noise floor of normal-equation Gram matrices $J^\top J$).

- **Universal Continuous Counterexample (`CE18`)**: Over any nontrivial ordered field $F$ ($\mathbb{R}, \mathbb{Q}$),
  $$f_A(x) = \operatorname{ReLU}(\operatorname{ReLU}(x+1)+2) - \operatorname{ReLU}(\operatorname{ReLU}(-x-1)+2), \quad f_B(x) = \operatorname{ReLU}(\operatorname{ReLU}(x-3)+5) - \operatorname{ReLU}(\operatorname{ReLU}(-x+3)+1)$$
  satisfy $\forall x \in F,\; f_A(x) = f_B(x) = x + 1$ with **0 dead units** on $[-4, 4]$, yet have **non-equivalent Layer-0 breakpoints** ($x=-1$ vs $x=+3$) and exact `expected_max = 9`, `batch_functional_dim = 4`, **`hidden_symmetry_deficit = 5`** in both Rust and Python.
- **Depth Sweep R2 ($d=3$, 24 trials each)**: Hidden-symmetry frequency rises from **0.0%** at $L=1$ (`wide_L1`, `bottleneck_L1`, mean deficit `0.00`) to **58.3%** (`wide_L2`, mean deficit `2.33`) and **50.0%** (`bottleneck_L2`, `1.58`) at $L=2$, reaching **100.0%** at $L=3$ (`wide_L3`, `8.29`; `bottleneck_L3`, `5.38`) and $L=4$ (`wide_L4`, `14.00`).

---

## 6. Benchmark R3: AlphaEdit Null-Space Projection vs. ROME vs. Nerune Read-Only Slots

Evaluating 8 sequential edits in $d = 32$ across preserved-subspace ranks $n_0 \in \{8, 16, 28, 32\}$ ([`observations_research_bidir_audit.json`](../../experiments/model_semantic_ir/observations_research_bidir_audit.json)):

| $n_0 / d$ (Null Dim) | Method | Edits Applied | Retention Max Err | Preserved $K_0$ Max Err | **Unseen Orth. OOD Max Err** | Modifies Base Weights |
| --- | --- | :---: | ---: | ---: | ---: | :---: |
| **`8 / 32`** (24) | ROME | 8/8 | `1.224` | `2.080` | `2.313` | Yes |
| | AlphaEdit (expanding nullspace) | 8/8 | `3.77e-15` | `4.34e-15` | **`2.550`** | Yes |
| | **Nerune Read-Only Slots** | **8/8** | **`7.11e-15`** | **`0.0`** | **`0.0`** | **No** |
| **`28 / 32`** (4) | AlphaEdit (expanding nullspace) | **4/8 (cliff)** | **`3.760`** | `2.98e-15` | **`4.035`** | Yes |
| | **Nerune Read-Only Slots** | **8/8** | **`3.55e-15`** | **`0.0`** | **`0.0`** | **No** |
| **`32 / 32`** (0) | AlphaEdit (expanding nullspace) | **0/8** | **`3.074`** | `0.0` | `0.0` | Yes |
| | **Nerune Read-Only Slots** | **8/8** | **`1.78e-15`** | **`0.0`** | **`0.0`** | **No** |

AlphaEdit excels when zero parameter overhead is required and preserved keys are fully known (`T91`), whereas Nerune Read-Only Slots avoid unseen OOD linear leakage (`CE19`) and the $\operatorname{rank}(K_0) \to d$ capacity cliff at the cost of small gated slot overhead (`+0.04%` in 3B/7B overlays) and gate trigger design.

---

## 7. Cerune Native Library (Luve) & Paletta 6-Route Cryptographic Verification

Using **Luve** (`Luve v0.2.0` Cerune documentation MCP server) and **Paletta** (6-route cryptographic verification harness):

- Implemented [`src/diff_verify.ceru`](../../src/diff_verify.ceru) and [`examples/bidir_differential_verify.ceru`](../../examples/bidir_differential_verify.ceru) (`ALL_NERUNE_DIFF_VERIFY_OK: true`, 4-route byte-identical in `scripts/verify_ci.py`).
- Built self-contained [`examples/paletta/program.ceru`](../../examples/paletta/program.ceru) (3,378 bytes, zero imports; `build ir` = 38.8 KiB, `build vm` = 46.2 KiB) and [`examples/paletta/plan.json`](../../examples/paletta/plan.json).
- Executed Paletta **`verify`** and **`replay`** under pinned `--permissions-sha256 b72d5af0dc002244b0ccc4669ecf070c690d8fe90e9cd2b3a8287b89b9879c40`, producing frozen [`examples/paletta/program.record.json`](../../examples/paletta/program.record.json) (`paletta-record-v2`): **`agreement: true, passed: true` across all 6 routes (`hir`, `mir`, `ssa`, `vm`, `saved-ir`, `saved-vm`, all 63 stdout bytes, exit 0)**.

---

## 7.5 Looped / Recurrent-Depth Transformers & Verified-iWSP (Benchmark R5)

Building on Huginn (`2502.05171`), Ouro (`2510.25741`), LoopFormer (`2602.11451`), DeepLoop (`2607.13491`), Jacobian Lens (`2609.01924`), and iWSP (`2611.18114`), [`looped_transformer.rs`](../../experiments/bidirectional_compiler/src/looped_transformer.rs) and [`src/nn/looped.ceru`](../../src/nn/looped.ceru) add bounded `while`-loop ⇄ `LoopedModel` compilation (preserving strict `F2` rejection for unbounded loops), $r$-step Coupled Loop Diff-IBP, dynamic exit-gate early halting, DeepLoop scaling audits, and a CEGIS Verified-iWSP feedback harness returning concrete `CounterexampleWitness` diagnostics:

- **R5a (`SiLU` contractive looped, $r=1..16$, `L_step=0.1500`)**: Coupled Loop Diff-IBP holds at **`1.40e-4`** (**1,055× tighter** than Naive IBP `0.1474`), strictly below the uniform all-depth Banach bound **`4.09e-4`** (`T97`).
- **R5b (DeepLoop residual scaling, $r=32$)**: Unscaled $\alpha=1.0$ blows up to **`4.29e9`** vs DeepLoop $\beta=(8r)^{-1/2}$ at **`6.96`** and $1/r$ at **`2.68`** (`CE21`).
- **R5c (Dynamic exit gate, $\eta=10^{-5}$ / max 16)**: Halts in mean **`4.88` loops** (max `5`, **3.28× fewer**) with max error **`3.08e-7`** vs fixed $r=16$ (`T99`).
- **R5d (Verified-iWSP, `CE22`)**: A candidate passing 100% on finite grid `{-1, 0, 1}` (`0.0` error) is refuted at continuous interior point `x=0.5` (`1.0` error).
- **Cerune 4-route parity**: [`examples/looped_transformer.ceru`](../../examples/looped_transformer.ceru) (`L1`–`L5`) passes all 4 Cerune execution routes byte-for-byte identically.

---

## 8. Lean 4 Formalization (`T86`–`T100`, `CE17`–`CE22`; 126/126 Audited)

[`BidirectionalDiffVerify.lean`](../../experiments/formal_verification/NeruneVerify/BidirectionalDiffVerify.lean), [`SmoothDiffVerify.lean`](../../experiments/formal_verification/NeruneVerify/SmoothDiffVerify.lean), and [`LoopedTransformer.lean`](../../experiments/formal_verification/NeruneVerify/LoopedTransformer.lean) add 15 universal theorems and 6 machine-checked counterexamples over `[LinearOrderedField F]`, audited via [`run_audit.py`](../../experiments/formal_verification/run_audit.py) (**126/126 declarations**, zero `sorryAx`, zero custom axioms):

- **T86** `arbitrary_depth_skip_passthrough_exact` (`[]`)
- **T87** `diff_ibp_relu_sound` (`[]`)
- **T88** `sism_scaled_relu_residual_sound` (`[propext]`)
- **T89** `margin_certified_top1_equivalence` (`[]`)
- **T90** `tropical_max_affine_relu_decomp` (`[]`)
- **T91** `alphaedit_nullspace_exact_preservation` (`[Quot.sound]`)
- **T92** `mvt_coupled_smooth_diff_ibp_sound` (`[]`)
- **T93** `mvt_centered_linear_diff_zonotope_sound` (`[propext]`)
- **T94** `readonly_swiglu_overlay_exact_cancellation_and_bound` (`[]`)
- **T95** `homogeneous_swiglu_norm_spike_tail_contraction` (`[Quot.sound]`)
- **T96** `looped_perturbation_geometric_bound` (`[]`)
- **T97** `looped_contraction_uniform_bound` (`[]`)
- **T98** `looped_residual_step_lipschitz_sound` (`[propext]`)
- **T99** `looped_exit_gate_error_bound` (`[propext]`)
- **T100** `looped_input_injection_exact_preservation` (`[]`)
- **CE17** `naive_independent_ibp_wrapping_counterexample` (`[]`)
- **CE18** `deep_relu_hidden_symmetry_counterexample` (`[]`)
- **CE19** `nullspace_ood_leakage_counterexample` (`[]`)
- **CE20** `relu_unit_slope_unsound_for_smooth_activations_counterexample` (`[]`)
- **CE21** `looped_unscaled_residual_exponential_blowup_counterexample` (`[]`)
- **CE22** `iwsp_finite_grid_overfit_continuous_refutation_counterexample` (`[]`)

---

## 9. Open Proof Obligations (`OPEN-1`–`OPEN-6`) & Reproduction

Six formal obligations remain explicitly open and tracked in [`observations_formal_v0.json`](../../experiments/formal_verification/observations_formal_v0.json): real `cerune-lang` operational semantics refinement (`OPEN-1`), Mathlib transcendental instantiation of `SmoothActCert` (`OPEN-2`), FloatLib `Binary 11 52` bit-level proof of Quantelia kernels (`OPEN-3`), universal Cerune 4-route `f64` equivalence (`OPEN-4`), decidable canonical CPWL forms for general $L \ge 2$ (`OPEN-5`), and host-language UTF-8/BPE refinement (`OPEN-6`).

```powershell
cargo test --release --manifest-path experiments/bidirectional_compiler/Cargo.toml
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_research_bidir_audit.py
experiments/model_semantic_ir/.venv/Scripts/python.exe -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
experiments/model_semantic_ir/.venv/Scripts/python.exe scripts/verify_ci.py --links
experiments/model_semantic_ir/.venv/Scripts/python.exe scripts/verify_ci.py --cerune <PATH_TO_CERUNE_EXE>
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/formal_verification/run_audit.py
```
