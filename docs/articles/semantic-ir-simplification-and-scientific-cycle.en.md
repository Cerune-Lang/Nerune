# A Scientific Research Cycle on a Bidirectional Neural Compiler: Certified Semantic-IR Simplification, 5-Family Counterexample Prediction, Tool-Split Verified-iWSP (120 Trials), Cross-Model S2 Transfer, and Paletta 6-Route Evidence

[日本語](semantic-ir-simplification-and-scientific-cycle.ja.md) | [Research Roadmap (JA)](../specs/bidirectional-compiler-research-roadmap.ja.md) | [Docs Index](../README.md) | [Previous Article: Verified-iWSP 98 Trials](verified-iwsp-real-llm-cegis.en.md)

---

## Executive Summary

In our prior live-LLM Verified-iWSP study (PR #11), `qwen2.5-coder:14b` failed on a 1D task whose hidden continuous specification is identically zero (`T5_interior_bump_ce22_trap`) by inflating a 9-parameter starter into a **141-parameter, depth-2** nested ReLU circuit. Rather than treating that failure as an anecdote about LLM reasoning or scaling model size, we operationalized a **five-milestone (M1–M5) scientific cycle** uniquely enabled by Nerune's bidirectional compiler (`Cerune HIR ⇄ Semantic IR ⇄ Neural Weights`):

$$\text{Observe} \longrightarrow \text{Extract Semantics} \longrightarrow \text{Unify Patterns} \longrightarrow \text{Formalize} \longrightarrow \text{Predict New Counterexamples} \longrightarrow \text{Verify}$$

Key verified results and honest boundaries:

1. **M1 — Certified Semantic-IR Simplifier (`ir_simplify.rs`, `nerune-neir simplify`, Lean 4 `T101`–`T106`)**:
   - Collapsed the live 14B `T5` circuit from **`141 → 22` parameters (`6.41×`)**, depth **`2 → 1`**, removing **`4` cancelled knots**, eliminating hidden-symmetry deficit (**`97 → 0`**), and tightening the single-box SISM `DifferentialZonotope` upper bound against zero by **`34.3%` (`3.969 → 2.609`)**, certified over `[-1, 1]` (`max_diff_ub = 4.18e-14`).
   - Honestly refuses depth collapse on irreducibly deep circuits (Telgarsky sawtooth) and reverts fail-closed whenever axis-aligned BnB cannot close a diagonal 2D kink within budget.
2. **M2 — Unified 5-Family Counterexample Taxonomy (`counterexample_taxonomy.json`) & Predicted `CE23`–`CE26`**:
   - Uniquely classified all **26** mechanized counterexamples (`CE1`–`CE26`) into 5 mathematical failure families (`F1`–`F5`) and verified **136/136 Lean 4 declarations** (`110` theorems, `26` counterexamples, `0 sorryAx`, `0` custom axioms).
   - Empirically verified predicted `CE25` (elastic-depth non-contractive looped aliasing: exact `0.0` match at `r=1..4` vs divergence `16.0` at `r=5` and `112.0` at `r=6`).
3. **M3 — 4-Arm IR-Guided & Witness-Only Tool-Augmented Verified-iWSP Ablation (120 Live Trials across 4B/7B/14B)**:
   - Added 3 iWSP-inspired shared primitives (`T8` 2D `max2`, `T9` 2D weighted $\ell_1$, `T10` Banach-contractive 4-step looped filter with $L_{\text{step}}=0.5$) to `T1`–`T7` and ran 4 controlled arms across `gemma3:4b` & `qwen2.5-coder:7b` (RTX 3070, 80 trials) and `qwen2.5-coder:14b` (Colab T4, 40 trials).
   - **Causal `CE26` suppression on 14B `T5`**: under `arm2` (SISM only), 14B reproduced the exact **141-param bloat and failed**; adding ONLY `nerune-neir simplify` (`arm3`, `0.107s` total overhead) kept peak size at **`9` params** and **solved `T5` to exact `0.0` in 2 LLM turns**.
   - **Neuro-symbolic split (`arm4`)**: LLM owns discrete Cerune structure while a pure-NumPy solver fits float literals **strictly from cumulative observed verifier witnesses (zero access to `spec_source`)**, followed by `nerune-neir simplify` and mandatory fail-closed continuous SISM certification. Aggregate verified pass rate jumped from **`5/30 (16.7%) → 24/30 (80.0%)`** (`6/10` on 4B, `9/10` on 7B, `9/10` on 14B) with **`0/24 (0.0%)` false passes** (vs **`3/4 = 75.0%`** false pass rate on accepted `arm1` finite-grid runs), while cutting 14B LLM latency **`2.91×` (`465.0s → 159.6s`)**.
   - **Discovered honest trade-off (`T9`)**: across all three model scales, `T9` remained unsolved because zero-offset canonicalization (`relu(x0 - 0.0) → relu(x0)`) eliminated the explicit offset literal and froze knot positions at `0.0`.
4. **M4 — Cross-Architecture Natural S2 Semantic Transfer & Live `CE24` Audit**:
   - Extracted an architecture-agnostic, SHA-256 signed S2 contract (`nerune-common-semantic-ir-v1`, verified by both Python and Pure Rust `nerune-neir verify-s2`) blindly from `Qwen2.5-0.5B` (`RMSNorm + SwiGLU`, purity `1.000`) and transferred it with zero shared weights/dimensions to `GPT-2 Small` (`LayerNorm + GELU`), achieving **`100% (8/8)`** unseen 6th-template pair accuracy, **`75% (6/8)`** top-1, **`0/6`** invariance flips (`L1 = 0.0`), **`ΔPPL = 0.000000`**, and **`0.0`** reversible unlink.
   - Empirically confirmed predicted **`CE24`** on real `SmolLM2-135M` (`3.0255×` live BOS norm spike): naive S1 additive transfer exploded real OOD prose **`ΔPPL = +43,772.95`** (`+38,500.23`), whereas S2 target-adaptive bias-free homogeneous SwiGLU (`T95`) maintained **`ΔPPL = -0.0018`** (`-0.0054`) and contracted under `3×` radial stress (`0.00144 → 0.0`). Honestly documented source-noise propagation (`GPT-2` `0.825` purity), small-target capacity limits (`SmolLM2-135M` unseen `50%`), and fail-closed `H8` open-vocabulary refusal.
5. **M5 — Paletta 6-Route Cryptographic Ledger & Luve Read-Only Evidence Bundle**:
   - Added [`examples/paletta/simplify_ce/program.ceru`](../../examples/paletta/simplify_ce/program.ceru) (2,907 B, zero imports) witnessing 14B `T5` `141p ≡ 22p`, `T101`–`T103`, `CE23`, `CE24`, `CE25`, and Telgarsky depth-2 across all **6 routes** (`hir`, `mir`, `ssa`, `vm`, `saved-ir`, `saved-vm`) with unmodified Paletta (`verify` + `replay`: `agreement: true, passed: true`), and published a Luve `luve-evidence`-compatible read-only fixed-summary ledger ([`examples/paletta/evidence_summary.json`](../../examples/paletta/evidence_summary.json)).

---

## 1. M1 & M2: Certified Simplification (`T101`–`T106`) and Predicted Counterexamples (`CE23`–`CE26`)

Inspecting the bloated 141-parameter depth-2 `qwen2.5-coder:14b` `T5` circuit with Nerune's One-Sided Jacobi SVD identifiability auditor revealed `batch_functional_dim = 24` against `expected_max = 121` — a **`hidden_symmetry_deficit = 97` (`80.2%` local redundancy)**. Formalizing depth-2→1 exact rewrites (`T101` clipped, `T102` positive shift, `T103` hat), hemisphere flip (`T104`), collinear bundle merge & knot cancellation (`T105`), and triangle-inequality composition (`T106`) in Lean 4 ([`SemanticSimplify.lean`](../../experiments/formal_verification/NeruneVerify/SemanticSimplify.lean)) enabled a 4-pass fail-closed Rust simplifier ([`ir_simplify.rs`](../../experiments/bidirectional_compiler/src/ir_simplify.rs)):

| Circuit (Domain) | Original Params / Depth | Simplified / Depth | Symmetry Deficit | Certification Outcome |
| --- | --- | --- | --- | --- |
| Live 14B `T5` (`[-1, 1]`) | `141` / `depth 2` | **`22` (`6.41×`)** / **`depth 1`** | **`97 → 0`** | **Certified** (`max_diff_ub = 4.18e-14`, 4 cancelled knots removed; 1-box SISM vs zero **`3.9694 → 2.6094`**, `34.3%` tighter) |
| `T5` starter hat (`[-1, 1]`) | `9` / `depth 2` | **`7`** / **`depth 1`** | `1 → 0` | **Certified** (`relu(x0) - 2*relu(x0 - 0.5)`) |
| Exact zero identity (`[-1, 1]`) | `depth 2` | **`2`** / **`depth 0`** | `→ 0` | **Certified** (`return 0.0;`) |
| Diagonal 2D clip (budget `32` boxes) | `depth 2` | Reverted to original | Preserved | **Fail-closed revert** (`certified = false, fail_closed_reverted = true`) |
| Telgarsky sawtooth (`[-1, 1]`) | `depth 2` | `depth 2` (refused) | Preserved | **Honest depth-collapse refusal** (`depth_collapse_applied = false`) |

Grouping all 26 Lean 4 counterexamples (`CE1`–`CE26`) into 5 structural failure families (`F1` domain/discretization, `F2` floating-point/smooth mismatch, `F3` cross-coordinate/norm coupling, `F4` dynamical/recurrent instability, `F5` non-identifiability/redundancy) in [`counterexample_taxonomy.json`](../../experiments/formal_verification/counterexample_taxonomy.json) directly predicted `CE23` (cancelled-knot perturbation sensitivity), `CE24` (cross-norm BOS spike additive misfire), `CE25` (elastic-depth looped aliasing: `r=1..4` exact match vs `r=5` diff `16.0`, `r=6` diff `112.0`), and `CE26` (CEGIS complexity inflation).

---

## 2. M3: 4-Arm Controlled Ablation across 3 Model Scales (120 Live Trials)

All 4 arms share the exact 10 tasks (`T1`–`T10`, zero parameter leakage in prompts), `max_turns = 6`, `temperature = 0.0`, `max_tokens = 1024`, and final continuous SISM soundness judgment. In `arm4`, the pure-NumPy solver receives **only** the LLM's Cerune code and cumulative `(x, spec(x))` counterexamples emitted by `nerune-neir verified-iwsp` — never `spec_source`.

| Model (Backend) | `arm1` (Finite Grid) | `arm2` (SISM CEGIS) | `arm3` (+ IR Simplify) | `arm4` (+ IR + Witness Solver + SISM) |
| --- | --- | --- | --- | --- |
| `gemma3:4b` (RTX 3070) | `0/10` (FP `1/1`, `114.5s`) | `0/10` (FP `0/0`, `123.1s`) | `0/10` (FP `0/0`, mean params `11.12→9.38`) | **`6/10`** (FP **`0/6`**, `1.0` call/pass, `69.9s`) |
| `qwen2.5-coder:7b` (RTX 3070) | `1/10` (FP `1/2`, `87.8s`) | `2/10` (FP `0/2`, `89.5s`) | `1/10` (FP `0/1`, mean params `10.5→10.1`) | **`9/10`** (FP **`0/9`**, `1.11` calls/pass, `38.2s`) |
| `qwen2.5-coder:14b` (Colab T4) | `0/10` (FP `1/1`, `449.4s`) | `3/10` (FP `0/3`, peak **`141p`**, `465.0s`) | **`4/10`** (FP `0/4`, peak **`17p`**, mean `23.7→10.3p`) | **`9/10`** (FP **`0/9`**, **`1.0`** call/pass, **`159.6s`**) |
| **Aggregate (120 trials)** | **`1/30 (3.3%)`** (FP **`3/4 = 75.0%`**) | **`5/30 (16.7%)`** (FP **`0/5 = 0.0%`**) | **`5/30 (16.7%)`** (FP **`0/5 = 0.0%`**) | **`24/30 (80.0%)`** (FP **`0/24 = 0.0%`**) |

**Three core takeaways**:
1. **Direct causal proof of `CE26` suppression**: on 14B `T5`, `arm2` again bloated to `141` params and failed, while `arm3` (adding ONLY `nerune-neir simplify`, `0.107s` overhead across 10 tasks) capped peak size at `9` params and solved `T5` to exact `0.0` in 2 turns.
2. **Capacity interaction & neuro-symbolic split**: on 4B/7B models, IR simplification alone reduced parameter count without overcoming multi-parameter arithmetic; separating discrete Cerune structure (LLM) from witness-only numeric solving (`arm4`) lifted sound pass rates to `60%` (4B) and `90%` (7B/14B) with zero false passes while cutting 14B LLM runtime `2.91×`.
3. **Discovered parameterization trade-off (`T9`)**: `T9_iwsp_2d_abs_l1_synth` failed across all 3 scales under `arm4` because `nerune-neir simplify` elided zero-offset starter literals (`relu(x0 - 0.0) → relu(x0)`), freezing knot positions at `0.0`. Canonical evaluation forms and editable optimization templates must therefore be kept distinct.

---

## 3. M4: Cross-Architecture S2 Transfer & Live `CE24` Verification

Using pure-NumPy read-only adapters ([`run_m4_cross_model_s2_transfer.py`](../../experiments/model_semantic_ir/run_m4_cross_model_s2_transfer.py), frozen in [`observations_m4_cross_model_s2_transfer.json`](../../experiments/model_semantic_ir/observations_m4_cross_model_s2_transfer.json)), we transferred blindly extracted S2 contracts (`nerune-common-semantic-ir-v1`, verified by both Python and Pure Rust `nerune-neir verify-s2`) across `GPT-2 Small (LN+GELU)`, `Qwen2.5-0.5B (RMSNorm+SwiGLU)`, and `SmolLM2-135M (RMSNorm+SwiGLU)`:

| Transfer Direction (Source Blind Purity) | S2 Unseen 6th Template (Pair / Top-1) | S2 Invariance `I` Flips / L1 | S2 OOD `ΔPPL` | `CE24` Control: Live Spike / Additive `ΔPPL` | `3×` Radial Stress (Additive vs Homogeneous `T95`) |
| --- | --- | --- | --- | --- | --- |
| **`Qwen2.5-0.5B → GPT-2 Small`** (**`1.000`**) | **`100.0% (8/8)` / `75.0% (6/8)`** | `0/6` / **`0.000000`** | **`0.000000`** | N/A (LayerNorm target) | N/A |
| `Qwen2.5-0.5B → SmolLM2-135M` (`1.000`) | `50.0% (4/8)` / `0.0%` | `0/6` / `0.000004` | **`-0.005437`** | **`3.0255×`** / **`+38,500.23`** | **`35,211.6`** vs **`0.000000`** |
| `GPT-2 Small → SmolLM2-135M` (`0.825`) | `50.0% (4/8)` / `0.0%` | `0/6` / `0.000008` | **`-0.001804`** | **`3.0255×`** / **`+43,772.95`** | **`34,402.2`** vs **`0.000000`** |
| `GPT-2 Small → Qwen2.5-0.5B` (`0.825`) | `50.0% (4/8)` / `50.0%` | `0/6` / `0.000440` | `+13.434590` | `1.4945×` / `0.0000` (sub-threshold) | **`3,501.0`** vs **`0.000000`** |

Every transfer preserved base-weight SHA-256 immutability and exact `0.0` reversible unlink. The contrast between `SmolLM2-135M` (`3.0255×` live BOS spike -> immediate `+43,773` additive PPL explosion vs `-0.0018` homogeneous) and `Qwen2.5-0.5B` (`1.4945×` sub-threshold on short OOD prose -> explodes at `3×` stress to `3,501.0` vs `0.0` homogeneous) directly confirms `CE24`, `T95`, and Pillar 2's $\kappa_t c_t > \tau$ threshold criterion. Meanwhile, noisy GPT-2 blind extraction (`0.825`), SmolLM2-135M final-layer linear separability limits (`50%` unseen), and fail-closed `H8` open-vocabulary refusal (`UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY`) cleanly delimit applicability.

---

## 4. M5: Paletta 6-Route Cryptographic Ledger & Luve Evidence Compatibility

Both [`examples/paletta/program.ceru`](../../examples/paletta/program.ceru) (`nerune-diff-verify`) and [`examples/paletta/simplify_ce/program.ceru`](../../examples/paletta/simplify_ce/program.ceru) (`nerune-simplify-ce`) passed unmodified Paletta `verify` and cryptographic `replay` across all **6 routes** (`hir`, `mir`, `ssa`, `vm`, `saved-ir`, `saved-vm`, `agreement: true, passed: true`), and are aggregated into [`examples/paletta/evidence_summary.json`](../../examples/paletta/evidence_summary.json) following Luve's `luve-evidence` fixed read-only summary exposure contract ([specification](../specs/nerune-paletta-luve-evidence.ja.md)).

## 5. Remaining Open Obligations

We maintain strict separation between proved abstractions, continuous SISM certificates, empirical benchmarks, and unresolved obligations: `OPEN-1` (end-to-end `cerune-lang` HIR operational semantics in Lean 4), `OPEN-2` (transcendental real-analysis proofs), `OPEN-3` (`FloatLib Binary 11 52` bit-exact rounding), `OPEN-4` (universal 4-route compiler equivalence), `OPEN-5` (general depth-$L\ge 2$ canonical reverse extraction), `OPEN-6` (open-vocab low-rank transfer), plus the newly identified M3 zero-offset parameterization trade-off and M4 source-purity gating.
