# Research Cycle 3 Synthesis: Two-Layer Zero-Rail SwiGLU, 3-Variable & k=3 Blind S2 Composition, VarPro Structural CEGIS, and 145 Lean 4 Declarations

[日本語版](cycle3-structural-cegis-zerorail-swiglu-and-3var-s2.ja.md) | [Docs Index](../README.md) | [Cycle 2 Technical Article (EN)](two-tier-ir-and-compositional-s2-transfer.en.md) | [Research Overview (JA)](../research-overview.ja.md) | [Research Roadmap (JA)](../specs/bidirectional-compiler-research-roadmap.ja.md)

---

## 1. Executive Summary

[Research Cycle 2 (PR #15 & PR #16)](two-tier-ir-and-compositional-s2-transfer.en.md) established Two-Tier Canonical IR, Hemisphere-Invariant SISM (HI-SISM), the label-free S2 purity gate, 100%-blind 2-variable orthogonal deflation, and the biorthogonal output basis $W = R(R^\top R)^{-1}$, while explicitly surfacing three empirical boundaries:

1. **SwiGLU Multi-Branch OOD Prose Spillover (Track 1)**: Reverse transfer `GPT-2 Small -> Qwen2.5-0.5B` achieved `100.0% (16/16)` on both 4-state modular linking and 4-state conjunctive full-vocabulary Top-1, yet widening a single bias-free SwiGLU cone caused **`+2.4302` (modular)** and **`+0.6943` (conjunctive)** `OOD_EN_PROSE ΔPPL`, breaching the `<= 0.05` safety contract.
2. **Sparse-Graph Fragmentation & Scaling Beyond 2 Binary Variables (Track 2)**: Fixed `n_fit = 96` fell below the Erdős–Rényi split-half connectivity threshold (false-quarantining `Qwen2.5-0.5B`), and blind S2 extraction remained limited to 2 binary variables.
3. **High-Dimensional Non-Convex Local Minima & Multi-Output / Depth-3 Verification (Track 3)**: Black-box numerical constant fitting stalled at error `0.0188` (`ub = 1.9004`) on `qwen2.5-coder:7b`'s 11-parameter `T9` candidate, and `nerune-neir verified-iwsp` was scoped to scalar ($m=1$) depth $\le 2$ tasks.

**Research Cycle 3 (PR #18 & PR #19)** addresses all three boundaries through Nerune's scientific loop (`Observation -> Semantic Extraction -> Formalization -> Prediction -> Controlled Verification`) while documenting every remaining failure boundary without overclaiming.

| Research Track | Primary Artifacts | Key Empirical Results | Honest Boundaries & Negative Results |
| --- | --- | --- | --- |
| **Lean 4 Formal Verification** | [`Cycle3Theory.lean`](../../experiments/formal_verification/NeruneVerify/Cycle3Theory.lean), [`counterexample_taxonomy.json`](../../experiments/formal_verification/counterexample_taxonomy.json) | **145/145 declarations clean** (116 theorems + 29 counterexamples, zero `sorryAx`, zero custom axioms): `T109`–`T112` plus `CE28` (widened-cone OOD spillover) and `CE29` (nuisance variance locking blind PC1). | Conditional algebraic guarantees over ordered fields; does not directly certify `f32`/`f64` rounding or natural text distributions (`OPEN-1`–`OPEN-6` remain open). |
| **Track 1: Two-Layer Zero-Rail SwiGLU (`T111` / `CE28`)** | [`run_cycle3_zerorail_and_3var_s2.py`](../../experiments/model_semantic_ir/run_cycle3_zerorail_and_3var_s2.py), [`observations_cycle3_zerorail_and_3var_s2.json`](../../experiments/model_semantic_ir/observations_cycle3_zerorail_and_3var_s2.json) | On the exact Cycle 2 `GPT-2 -> Qwen2.5-0.5B` benchmark (zero OOD leakage), `L22 -> L23` Double-Zero multiplicative gating achieves **`100.0% (16/16)`** modular with **`OOD ΔPPL = +0.000001`** (**`2,430,208×` reduction** from `+2.4302`), **`100.0% (16/16)`** 4-state conjunctive full-vocab Top-1 with **`OOD ΔPPL = 0.000000`**, `0/6` Invariance flips (`max L1 = 0.0`), and exact **`0.0`** residual under `5×` OOD norm spikes. On `SmolLM2-135M`, 4-way conjunctive argmax doubles (`43.75% -> 87.50%`) at `ΔPPL = +0.000003`. | Single-layer strict `T111` control drops `j4_top1` to **`50.0%`**, confirming `CE28` is structural rather than merely a negative-bank size effect. `SmolLM2-135M` remains `0%` full-vocab Top-1 at matched `amp = 95` (`87.5%` 4-way argmax). |
| **Track 2.1: Adaptive Erdős–Rényi Connectivity Sampler** | `run_cycle3_zerorail_and_3var_s2.py`, [`common_semantic_ir.py`](../../experiments/model_semantic_ir/common_semantic_ir.py), [`common_semantic_ir.rs`](../../experiments/bidirectional_compiler/src/common_semantic_ir.rs) | Label-free algebraic connectivity monitoring (`min_half_lcc == 1.0`, Fiedler $\lambda_2(L_{\text{norm}}) \ge 0.05$) automatically expands `Qwen2.5-0.5B` to **`n_fit = 288`**, achieving full connectivity and passing (`purity = 1.000`, `cut = 0.916`, `split_half = 1.000`, accepted by Pure Rust `verify-s2`). | `GPT-2 Small` (`L8 END`) reaches full connectivity at **`n_fit = 384`** (`min_hf2 = 0.325`) yet still fails `cut = 0.648 < 0.70` and stays quarantined (`REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`), proving a genuine representation-purity defect rather than graph sparsity. |
| **Track 2.2: 3-Variable ($2^3 = 8$ States) Multi-Site Blind S2 & 6×6 Biorthogonal Linking (`T112` / `CE29`)** | Same (64 train / 32 strictly unseen prompts with unseen templates, names, and nouns `tea`/`email`; chance = `12.5%`) | 100%-blind extraction of all 3 variables on `Qwen2.5-0.5B` (`L13 RARE_DUP_2`: `V1=100%`, `V2=100%`; multi-site `L13 ITEM_POS`/`L13 END`: `V3=100%`; pairwise angles `89.6°–90.0°`). `6×6` biorthogonal 3-module linking achieves `0.0%` composition loss across all 3 target architectures, all $3! = 6$ linking permutations commute ($\le 3.8\times 10^{-5}$), exact `0.0` unlink, and `gpt2 -> qwen2.5` (Zero-Rail) reaches **`100.0% (32/32)`** unseen 8-way modular (`ΔPPL = +0.000513`) and **`81.25% (26/32)`** 8-state full-vocab Top-1 (`ΔPPL = 0.0`). | Single-site `L13 RARE_DUP_2` fails `V3` (`50.0%`, causal mask + `CE29`), and `L19 END` degrades to `75.0%` (`CE29`). `GPT-2` target reaches `78.12%` 8-way modular (`38.7×` crosstalk drop, `ΔPPL = 0.0`) but `43.75%` 8-state conjunctive (`9.38%` Top-1); `SmolLM2-135M` reaches `43.75%` modular (`3.5×` chance) and `15.62%` conjunctive. |
| **Track 2.3: 3-Valued Categorical Variable ($k = 3$)** | Same (48 train across 12 nouns / 24 strictly unseen across `tea`/`email`/`clock`; chance = `33.3%`) | Blind 2D-PCA clustering achieves `91.67%` on `Qwen2.5` (`L13 ITEM_POS`) and `100.0%` on `GPT-2` (`L8 ITEM_POS`); signed $k=3$ S2 contract passes Python & Rust. `gpt2 -> qwen2.5` (Zero-Rail) achieves **`83.33% (20/24)`** 3-way argmax and **`66.67% (16/24)`** full-vocab Top-1 at **`OOD ΔPPL = 0.0`**. | `qwen2.5 -> gpt2` stalls at **`33.33%` (chance)** despite `GPT-2`'s `100%` `L8 ITEM_POS` clustering: by `L11 END (" to")`, `GPT-2 Small` (124M) drops 3-way object-noun taxonomy in favor of IOI name prediction (*target-layer information-retention bottleneck*). |
| **Track 3: VarPro Structural Solver (`T110`) & Rust $m \ge 2$ / Depth-3 Verified-iWSP** | [`looped_transformer.rs`](../../experiments/bidirectional_compiler/src/looped_transformer.rs), [`run_cycle3_structural_cegis.py`](../../experiments/model_semantic_ir/run_cycle3_structural_cegis.py), [`observations_cycle3_structural_cegis_local.json`](../../experiments/model_semantic_ir/observations_cycle3_structural_cegis_local.json) | Deterministic replay on Cycle 2's frozen `7B T9` failure collapses 11D -> 2D nonlinear knots + 5D exact `lstsq`, turning `ub = 1.9004` (rejected) into **`ub = 4.43e-14` in `79 ms` (`42×` faster)**. Across **56 live RTX 3070 trials** (14 tasks including depth-3 `T13` & 2-output `T14`, `0` `llm_error`, `0` false passes): `gemma3:4b` `11/14 -> 12/14 (85.7%)` (`2.06×` faster solver), `qwen2.5-coder:7b` `12/14 -> 13/14 (92.9%)`, both passing `T13` and `T14` (`ub = 0.0`, `44–45 ms`). | `qwen2.5-coder:7b T2` fails in both arms due to LLM emitting structurally incomplete hinge topologies (causing VarPro to spend `15.9s` attempting to salvage 6 malformed turns). `gemma3:4b T4/T11` remain unsolved in both arms. |

---

## 2. Lean 4 Cycle 3 Formalization (`Cycle3Theory.lean`: 145/145 Clean)

[`experiments/formal_verification/NeruneVerify/Cycle3Theory.lean`](../../experiments/formal_verification/NeruneVerify/Cycle3Theory.lean) adds four theorems (`T109`–`T112`) and two counterexamples (`CE28`, `CE29`) verified by the dependency-free Lean 4 (`v4.36.0`) kernel with zero `sorryAx` and zero custom axioms ([`observations_formal_v0.json`](../../experiments/formal_verification/observations_formal_v0.json): 116 theorems + 29 counterexamples = **145/145 declarations**):

- **`T109` (`hi_sism_antiparallel_relu_residual_sound`)**: Certifies $|\operatorname{ReLU}(-(s z_{\text{ref}}) + r) - s(\operatorname{ReLU}(z_{\text{ref}}) - z_{\text{ref}})| \le |r|$, formalizing Cycle 2's anti-parallel HI-SISM pairing.
- **`T110` (`varpro_active_set_affine_elimination_exact`)**: Proves exact linearity of outer weights and biases given fixed active-set hinge knots, grounding Variable Projection (VarPro) least-squares elimination.
- **`T111` (`multibranch_swiglu_negative_cone_margin_contraction`)**: Proves negative-cone margin contraction under $s \ge 1$ BOS norm spikes when $|\Delta| \le \eta m$ ($\eta < 1$), plus Two-Layer Zero-Rail multiplicative annihilation ($g \cdot 0 = 0$).
- **`T112` (`sequential_orthogonal_deflation_preserves_remaining_factors`)**: Proves that orthogonal projection $P_{u_1}^\perp$ exactly annihilates factor 1 while preserving orthogonal factor 2 without distortion.
- **`CE28` (Family `F2`)**: Concrete witness of widened single-layer cone OOD spillover ($\operatorname{ReLU}(-2+3)=1$) annihilated by Two-Layer Zero-Rail ($1 \cdot 0 = 0$).
- **`CE29` (Family `F3`)**: Concrete witness where orthogonal nuisance variance ($9 > 1$) locks blind PC1 to $2/4 = 50\%$ purity.

All 29 counterexamples map uniquely onto the five structural families (`F1`–`F5`) in [`counterexample_taxonomy.json`](../../experiments/formal_verification/counterexample_taxonomy.json).

---

## 3. Track 1: Breaking the SwiGLU Multi-Branch OOD Prose Barrier (`T111` / `CE28`)

### 3.1 Mechanism: Two-Layer Zero-Rail Multiplicative Domain Gate (`L_{last-1} -> L_{last}`)

In a single bias-free SwiGLU layer ($\operatorname{SiLU}(x \cdot w_{\text{gate}}) \cdot (x \cdot w_{\text{up}})$), separating $2^K$ states forces $w_{\text{gate}}$ to widen beyond the OOD negative cone (`CE28`), while a non-orthogonal $w_{\text{up}}$ propagates every leaked token into the residual stream. Our **Two-Layer Zero-Rail** keeps base weights strictly read-only and bias-free while decoupling domain detection from multi-branch state routing across two consecutive layers (using 16 general-English calibration negatives strictly disjoint from held-out `OOD_EN_PROSE` and `INVARIANCE_EVAL_PROMPTS`):

1. **Upstream Narrow Domain Rail (`L_{last-1}`, +1 unit)**: Pure domain detector $w_{\text{dom}}^{(L-1)}$ with zero state-axis widening, writing along the bottom singular vector $r_{\text{rail}}$ of calibration-prose `ln2[L_last]`. On all unseen OOD prose tokens, `L_{last-1}` alone emits exact `0.0` (`ΔPPL = 0.00000000`).
2. **Downstream Double-Zero State Readout (`L_{last}`, $K$ biorthogonal units)**:
   - Sets $w_{\text{up}} = w_{\text{rail}}$ (prose-covariance-whitened rail direction), annihilating OOD prose multiplicatively (`T111`).
   - Uses the ~2× deeper negative-cone margin created by the orthogonal rail shift (`neg_dom_max = -0.2070` on `Qwen2.5-0.5B`) to cap `w_gate` strictly within $\eta = 0.72$ of the negative cone.

### 3.2 Controlled 3-Way Ablation on the Exact Cycle 2 Benchmark (Zero OOD Leakage)

| Target Model | Architecture (Read-Only Bias-Free SwiGLU) | Added Params | Modular 4-Way Unseen Acc | Modular OOD `ΔPPL` | Conjunctive 4-Way argmax / **Full-Vocab Top-1** | Conjunctive OOD `ΔPPL` | Invariance $I$ Flips / Max L1 | `5×` Norm-Spike Max Delta (Mod / Conj) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen2.5-0.5B`**<br>(Base PPL `55.4191`) | Cycle 2 Single-Layer Widened (`L23`) | 10,752 | `100.0%` | **`+2.430208`** (Fail) | `100.0%` / `100.0%` | **`+0.694272`** (Fail) | `0/6` / `0.0628` | `29.4386` / `27.3217` |
| | Single-Layer Strict `T111` + Expanded Neg (`L23`) | 10,752 | `100.0%` | `0.000000` | **`50.0%` / `50.0%`** (`CE28`) | `0.000000` | `0/6` / `0.0000` | `0.0` / `0.0` |
| | **Cycle 3 Two-Layer Zero-Rail (`L22 -> L23`)** | **13,440** | **`100.0%`** | **`+0.000001`** (**`2.43M×` drop**) | **`100.0%` / `100.0%`** | **`0.000000`** | **`0/6` / `0.0000`** | **`0.0` / `0.0`** |
| **`SmolLM2-135M`**<br>(Base PPL `65.6213`) | Cycle 2 Single-Layer Widened (`L29`) | 6,912 | `50.0%` (`gen=100%`) | `-0.005312` | `43.75%` / `0.0%` | `-0.006298` | `0/6` / `5.9e-5` | `8.7e-7` / `6.9e-7` |
| | Single-Layer Strict `T111` + Expanded Neg (`L29`) | 6,912 | `50.0%` (`gen=87.5%`) | `-0.000001` | `62.50%` / `0.0%` | `0.000000` | `0/6` / `1.0e-6` | `0.0` / `0.0` |
| | **Cycle 3 Two-Layer Zero-Rail (`L28 -> L29`)** | **8,640** | **`62.5%`** (`gen=100%`) | **`+0.000022`** | **`87.50%`** (`2×` gain) / `0.0%` | **`+0.000003`** | **`0/6` / `4.4e-5`** | **`0.0` / `0.0`** |

Because the single-layer strict `T111` control with the exact same expanded negative bank collapses 4-state conjunctive accuracy to `50.0%`, the breakthrough is causally attributable to the **Two-Layer Zero-Rail separation (`T111`)**, not negative-bank augmentation alone. Exact reversible unlink (`0.0`) and modular commutativity ($\le 7.6\times 10^{-6}$) hold on both models.

---

## 4. Track 2: Adaptive Erdős–Rényi Connectivity, 3-Variable ($2^3=8$) & $k=3$ Blind S2 Composition

### 4.1 Adaptive Erdős–Rényi Graph-Connectivity Sampler (Track 2.1)

Monitoring label-free algebraic connectivity (`lcc_frac == 1.0` and normalized Laplacian Fiedler eigenvalue $\lambda_2(L_{\text{norm}}) \ge 0.05$ across both the full graph and all 5 disjoint 50/50 split halves) across `n_fit = 64..384`:

- **`Qwen2.5-0.5B` (`L13 RARE_DUP_2`)**: Starts fragmented at `n_fit = 64..224` (`min_hf2 = 0.0`), automatically selects **`n_fit = 288`** (`min_hlcc = 1.0`, `min_hf2 = 0.261`), and passes cleanly (`cut = 0.916`, `split_half = 1.000`, unsealed purity **`1.000`**, accepted by Pure Rust `nerune-neir verify-s2`).
- **`GPT-2 Small` (`L8 END`)**: Expands to **`n_fit = 384`**, achieves full connectivity (`min_hlcc = 1.0`, `min_hf2 = 0.325`), yet still fails `cut = 0.648 < 0.70` (unsealed purity `0.875`) and is rejected fail-closed in both Python and Pure Rust (`REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`).

### 4.2 3-Variable ($2^3 = 8$ States) Multi-Site Blind Discovery & 6×6 Biorthogonal Linking (Track 2.2)

Evaluated on a balanced $2 \times 2 \times 2$ multi-template corpus (64 train prompts across 4 templates × 8 nouns; 32 strictly unseen prompts across 2 unseen templates × 4 unseen cross-gender name pairs × strictly unseen nouns `tea`/`email`; chance = `12.5%`):

- **Multi-Site 100%-Blind Source Discovery (`Qwen2.5-0.5B`)**:
  - `L13 RARE_DUP_2`: `V1 = IO_POSITION` **`100.0%`** (`cut = 0.959`, `sh = 0.994`), deflated `V2 = SUBJECT_GENDER` **`100.0%`** (`T112`, `sh = 0.900`), while attempting `V3` at `RARE_DUP_2` honestly fails at **`50.0%`** (causal masking before `{item}` + `CE29`).
  - `L13 ITEM_POS` & `L13 END`: Blind PC1 recovers `V3 = ITEM_CATEGORY` at **`100.0% (64/64)`** (`sh = 1.000`; pairwise angles `90.00° / 89.94° / 89.60°`), whereas late layer `L19 END` degrades to **`75.0%`** (`CE29`).
- **3-Module Parallel Linking (`Module_POS ⊕ Module_GENDER ⊕ Module_CATEGORY`) & 8-State Conjunctive Readout** (all 3 `parallel_3var` S2 contracts independently verified in both Python and Pure Rust; Rust `common_semantic_ir_tests` now cross-verifies **24/24** recorded Python S2 contracts):

| Transfer Direction (6 Output Tokens) | Naive 8-Way Parallel (Max Crosstalk) | **6×6 Biorthogonal 8-Way Parallel** (Crosstalk / Reduction) | Per-Var Single vs Composed (`POS / GEN / CAT`) | All $3! = 6$ Perms Max Diff / Unlink | Parallel OOD `ΔPPL` | 8-State Conjunctive argmax / Top-1 (OOD `ΔPPL`) |
| --- | --- | --- | --- | --- | ---: | --- |
| **`gpt2_small -> qwen2.5_0.5b`** (Zero-Rail `L22 -> L23`) | `68.75%` (`10.172`) | **`100.0% (32/32)`** (`1.020`, `10.0×`) | `100% / 100% / 100%` (`0%` loss) | `1.14e-5` / **`0.0`** | **`+0.000513`** | **`81.25%` / `81.25%`** (`0.000000`) |
| **`qwen2.5_0.5b -> gpt2_small`** (100% Blind, GELU `L11`) | `65.62%` (`12.007`) | **`78.12% (25/32)`** (`0.310`, **`38.7×`**) | `84.4% / 87.5% / 100%` (`0%` loss) | `3.82e-5` / **`0.0`** | **`0.000000`** | `43.75%` / `9.38%` (`0.000000`) |
| **`qwen2.5_0.5b -> smollm2_135m`** (100% Blind, Zero-Rail `L28 -> L29`) | `18.75%` (`3.523`) | **`43.75% (14/32)`** (`0.051`, **`69.0×`**) | `90.6% / 65.6% / 62.5%` (`0%` loss) | `4.77e-6` / **`0.0`** | **`-0.000001`** | `15.62%` / `0.0%` (`0.000000`) |

### 4.3 3-Valued Categorical Variable ($k = 3$) & Target-Layer Retention Bottleneck (Track 2.3)

On a 3-class corpus (`Food/Drink`, `Document/Message`, `Tool/Hardware`; 48 train across 12 nouns / 24 strictly unseen across `tea`/`email`/`clock`; chance = `33.3%`), blind 2D-PCA clustering achieves `91.67%` on `Qwen2.5-0.5B` (`L13 ITEM_POS`) and `100.0%` on `GPT-2 Small` (`L8 ITEM_POS`). Cross-model transfer `gpt2_small -> qwen2.5_0.5b` (Zero-Rail) reaches **`83.33% (20/24)`** 3-way argmax and **`66.67% (16/24)`** full-vocab Top-1 at **`OOD ΔPPL = 0.0`**, whereas `qwen2.5_0.5b -> gpt2_small` stalls at **`33.33%` (chance)** (`OOD ΔPPL = 0.0`) because `GPT-2 Small`'s final layer at `" to"` discards fine-grained 3-way object-noun taxonomy in favor of IOI person-name prediction.

---

## 5. Track 3: VarPro Active-Set Structural Solver (`T110`) & Rust $m \ge 2$ / Depth-3 Verified-iWSP

- **Rust Extension (PR #18)**: `nerune-neir verified-iwsp` now accepts comma-separated multi-output function specs/candidates (`m >= 2` via `compile_multi_output_hir_to_deep_mlp`) and depth-3 nested compositions, verified by `test_cycle3_multi_output_and_depth3_verified_iwsp_cli` and the full release Rust suite.
- **Frozen `7B T9` Causal Replay**: Replaying Cycle 2's exact Turn-1 `qwen2.5-coder:7b` `T9` candidate (`11` literals), black-box optimization fails (`ub = 1.9004`, `3,331 ms`), while strict anti-leakage VarPro (`T110`) collapses 11D -> **2D knot search + 5D exact `lstsq`** and certifies **`ub = 4.43e-14` in `78.98 ms` (`42.2×` faster)**.
- **56 Live RTX 3070 Trials** (14 tasks `T1`–`T14` including depth-3 `T13` & 2-output `T14`, `0` `llm_error`, `0` false passes):

| Model (RTX 3070) | Arm | Pass (All 14) | False Pass | `T9` | `T12` (Depth 2) | **`T13` (Depth 3)** | **`T14` (2-Out)** | LLM Time | Solver Time |
| --- | --- | ---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **`gemma3:4b`** | `arm5_two_tier_blackbox` | `11/14 (78.6%)` | `0` | PASS | PASS | PASS | FAIL | `86.69 s` | `1.945 s` |
| | **`arm6_two_tier_varpro_structural`** | **`12/14 (85.7%)`** | **`0`** | **PASS** (`23.9 ms`, `4.4e-14`) | **PASS** | **PASS** (`74.2 ms`) | **PASS** (`45.3 ms`, `ub=0.0`) | **`73.36 s`** | **`0.943 s`** (`2.06×`) |
| **`qwen2.5-coder:7b`** | `arm5_two_tier_blackbox` | `12/14 (85.7%)` | `0` | PASS | PASS | PASS | FAIL | `80.45 s` | `15.182 s` |
| | **`arm6_two_tier_varpro_structural`** | **`13/14 (92.9%)`** | **`0`** | **PASS** (`24.7 ms`, `4.4e-14`) | **PASS** | **PASS** (`67.2 ms`) | **PASS** (`44.5 ms`, `ub=0.0`) | **`55.59 s`** | `19.415 s` |

**Honest Boundaries**: `qwen2.5-coder:7b T2` fails in both arms because the LLM emits structurally defective hinge topologies (consuming `15.9s` of VarPro search across 6 failed turns), and `gemma3:4b T4/T11` remain limited by 4B syntax/3D structural generation.

---

## 6. Reproduction Commands

```powershell
py -3 experiments/formal_verification/run_audit.py
cargo test --release --manifest-path experiments/bidirectional_compiler/Cargo.toml
py -3 -m unittest discover -s experiments/model_semantic_ir -p "test_*.py"
py -3 experiments/model_semantic_ir/run_cycle3_zerorail_and_3var_s2.py
py -3 experiments/model_semantic_ir/run_cycle3_structural_cegis.py --models gemma3:4b,qwen2.5-coder:7b
```

Open proof obligations (`OPEN-1`–`OPEN-6`) remain explicitly unclosed and outside the certified scope.
