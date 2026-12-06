# Nerune Issue #1 Progress Report Draft (English)

> [!NOTE]
> **Historical Snapshot (Phase 4c)**: This document is an early progress-report draft for Issue #1. For the current status, latest specifications, and active research plan, see the [Root README](../../README.en.md) and [Documentation Index](../README.md).

[日本語草稿](issue1-progress-report-draft.ja.md)

This draft is formatted for posting as a progress update comment on [Nerune Issue #1](https://github.com/Cerune-Lang/Nerune/issues/1) (intentionally without an `@` mention, so thread participants receive normal thread updates without pressure to reply).

---

## Progress Update: Bidirectional Verification of Model Semantic IR on Small ReLU MLPs (Phases 1–4c + Cerune Reproduction)

Following up on the earlier suggestion in this thread to freeze two held-out input sets up front (cases predicted to change vs. cases predicted to remain unchanged), I ran a series of small-scale ReLU MLP experiments in Python (NumPy/SciPy) across Phases 1–4c (19 automated unit tests and 8 unrounded observation logs) to map both **where** a Model Semantic IR works and **where it breaks down**, and then ported the core IR v2 contracts back into Cerune as an independent reproduction.

> **Transparency note**: Implementation, experimental design, and analysis were assisted by **Gemini 4 Neon High**, alongside an independent methodological audit by **ChatGPT (High)** before Phase 4. Every reported figure below is generated directly by deterministic executable scripts, automated unit tests, raw unrounded JSON logs, and Cerune execution runs.

All code, tests, raw JSON logs (English keys/identifiers), and narrative design docs (Japanese) are recorded in the repository:
- [Experiment scripts, unit tests, and raw observation JSONs (English)](https://github.com/Cerune-Lang/Nerune/tree/main/experiments/model_semantic_ir)
- [Research design & independent review audit (ja)](https://github.com/Cerune-Lang/Nerune/blob/main/docs/model-semantic-ir-research-design.ja.md)
- [Experiment log & full Phase 1–4c results (ja)](https://github.com/Cerune-Lang/Nerune/blob/main/experiments/model_semantic_ir/README.md)
- [Cross-phase synthesis & ecosystem design (ja)](https://github.com/Cerune-Lang/Nerune/blob/main/docs/model-semantic-ir-synthesis-p34.ja.md)

### Protocol

For every edit case:
1. Extract a canonicalized **Model Semantic IR** from the model weights (factoring out hidden-unit permutation symmetry $S_H$ and positive scaling symmetry $\mathbb{R}_+^*$).
2. **Before touching any weights**, freeze three disjoint held-out sets strictly from the IR's own rules (with boundary margin $\epsilon = 0.04$):
   - **Effect set ($E$)**: inputs predicted by the edited IR to change behavior.
   - **Invariance set ($I$)**: inputs predicted by the edited IR to stay unchanged.
   - **Boundary set ($B$)**: points within margin $\epsilon$ of the transition boundary, tracked separately (plus an out-of-distribution shell $D_{\text{OOD}} = [-2, 2]^d \setminus [-1, 1]^d$).
3. Apply write-back **without exposing $(E, I, B)$ to the write-back method**, then evaluate the edited weights on the pre-frozen sets.

### Key Empirical Findings (Successes & Failure Boundaries)

All experiments so far use **noiseless synthetic piecewise-linear ground-truth tasks** on small ReLU MLPs — intentionally the cleanest possible regime where true hinge structure exists by construction. Even in this favorable setting, sharp boundaries between success and breakdown emerged:

1. **Loss-Function Confound Separation & Structural Duality (Phase 4a)**
   - On the **exact same** 4-output architecture (`2 -> 12 -> 4`) and identical `argmax` classification edits, changing only the training loss produced a sharp duality:
     - `Cross-Entropy` (ranking-only): direct bundle weight patch **`0/10`** (`mean best_cos = 0.9856`), while frozen-Layer-1 readout-only editing (Stage 1.5) passed **`9/10`**.
     - `MSE-on-Logits` (continuous function constraint): direct bundle weight patch **`10/10`** (`mean best_cos = 0.9999999`, Eff `1.000`, Loc `1.000`), while Stage 1.5 dropped to **`7/10`** because redundant oblique basis units disappeared.
   - On an identical 1-output binary classification task, direct patch pass rate increased monotonically with loss geometric constraint: `BCE (1/5)` -> `Squared Hinge (2/5)` -> `MSE-on-Margin (5/5)`.

2. **Domain-Scoped Three-Valued Epistemics & Dead-Unit Allocation (Phases 2–4a)**
   - Using exact $\ell_1$ hypercube bounds on $D = [-1, 1]^d$ ($\max_{x \in D}(w_i \cdot x + b_i) = \|w_i\|_1 + b_i$), we separated 7 strict unit states: `mathematically_dead(D)`, `constant_active(D)` ($w=0, b>0$), `mathematically_always_on(D)`, `exact_zero_output`, `negligible_contrib(tol)`, `empirically_unobserved_rare_corner(D)`, and `observed_boundary(D)`.
   - As input dimension scaled $d = 8 \to 16 \to 32$, rare-corner units (never firing on 4,096 Monte-Carlo probes yet active at extreme hypercube corners) grew monotonically (`1 -> 2 -> 5`). Moreover, units that were mathematically dead on $D_{\text{ID}} = [-1, 1]^d$ still woke up on $D_{\text{OOD}} = [-2, 2]^d$ (1 unit in 2D, 2 units in 16D). Thus, every IR claim must be explicitly paired with its certified domain $D$, marking outside regions as `unknown`.
   - When `mathematically_dead(D)` units (or paired 2-layer L1->L2 dead channels / L1-tap->L2-dead channels) were available, allocating them yielded **exact `0.0` leakage on $I$** (both ID and OOD), even rescuing low-capacity models where gradient solvers failed.
   - Separating canonical-model evaluation from independent region-table lookup in 2-layer MLPs also exposed real `unknown_region` probe misses (`0.02%–1.62%` in 2D; up to `9.38%` in 8D under interacting rules) that naive forward evaluation hides.

3. **Blind Discovery & Compositional Interaction Breakdown (Phase 4b)**
   - Removing all oracle normals/functions via a task-agnostic generic IR edit DSL (`shift_bundle` / `scale_bundle_output` by `bundle_id` only), we tested blind discovery on hidden models ($d=6$, ground truth unsealed post-hoc):
     - `secret_4hinge_mse`: **`Precision = 1.0, Recall = 1.0, False Discoveries = 0.0`**, generic edits passed `12/12`.
     - `secret_3hinge_bce`: `Recall = 1.0`, but **8.0 spurious oblique bundles** dropped **`Precision = 0.274`**.
     - `k = 2 -> 4 -> 6` interacting 2-layer AND (`min`) / XOR (`|a - b|`) in fixed $d=8$: observed regions exploded `17.5 -> 221 -> 633.5` (up to `873`, `unknown_region_rate` up to `9.38%`). Notably, for $k=2$ continuous AND (`min`), the 2-layer MLP achieved `0.00022` MAE using only 2 Layer-1 bundles that did **not** match the human-written input rules (`L1 Recall = 0.0`), showing non-unique multi-layer decomposition even on a clean synthetic teacher.

4. **Comparison Against Fine-Tuning, Retraining, and Black-Box Adapters (Phase 4c / RQ5)**
   - **Where IR wins decisively**: In the aligned/direct-editable regime (2D & 16D regression), `IR_direct_hybrid` (Bundle + certified dead-unit allocation) ran in **`3.9 ms`** (`0` gradient evals, `0` extra params) vs. `156 ms` for `FT_with_replay` (**40–50x faster**) and `406 ms` for scratch retraining (**>100x faster**), with **`0.0` leakage on both ID and OOD**. Under 3 sequential edits (`B1 -> B2 -> B3`), `IR_direct_hybrid` achieved `0.0010` overall OOD MAE — **140x lower** than `FT_with_replay` (`0.1397`).
   - **Where IR does NOT win**: On unaligned Cross-Entropy classifiers where direct patching is blocked, falling back to full-network `IR_stage2` (`1647 ms`, OOD pass `1/6`) was **slower and worse on OOD** than both `FT_with_replay` (`289 ms`, OOD `3/6`) and a `BlackBox_residual` adapter (`505 ms`, OOD `5/6`, though paying `+60` extra inference parameters with no weight provenance). Low-DOF `IR_stage1_5_readout` (`251 ms`, `0` extra params) matched or slightly outperformed `FT_with_replay`.
   - Across all direct-patch evaluations (Phases 1–4a, including a single-shot Locked Holdout on unseen $37^\circ$-rotated 4-hinge tasks in $d=2, 12$), pre-edit structural conflict checks achieved **`0` unwarned failures (FN = 0)**.

Overall, the pre-frozen $(E, I)$ protocol proved essential for separating genuine structural correspondence from overfitted re-optimization. The core value of Model Semantic IR appears to lie in **direct geometric patching, certified dead-unit channels, pre-edit conflict warnings, and domain-scoped provenance**, rather than acting as a slower replacement for replay fine-tuning when representations are unaligned.

### Independent Cross-Language Reproduction in Cerune

As an independent reproduction outside Python/NumPy, I ported the core Model Semantic IR v2 contracts ($\ell_1$ domain certification, strict 7-state unit classification, permutation/scaling canonicalization, task-agnostic generic IR edit DSL, pre-frozen $(E, I, B)$ falsification, and certified `MathematicallyDead` allocation) directly into Cerune under Nerune. Because Nerune does not yet have an autograd/training loop, this Cerune suite currently tests the IR contracts on analytic / handcrafted ReLU MLP weights rather than training inside Cerune:

- Core module: [src/semantic_ir.ceru](https://github.com/Cerune-Lang/Nerune/blob/main/src/semantic_ir.ceru)
- Verification suite: [examples/model_semantic_ir_v2.ceru](https://github.com/Cerune-Lang/Nerune/blob/main/examples/model_semantic_ir_v2.ceru)

Running all 6 checks (`T1`–`T6`, including ID/OOD edits, OOD wake-up audit, and negative no-op/leakage rejections) across all 4 Cerune execution routes (`cerune run`, `cerune run-mir`, `cerune run-mir --ssa`, and `cerune run-vm`) produced byte-for-byte identical output and matched the Python reference (`ext_diff = 2.220446049250313e-16`, `n_e / n_i / n_b = 119 / 170 / 0`, exact `0` invariance leakage on `I`).

### Current Limitations & Planned Next Tests

Several key limitations remain untested, and I plan to investigate them next:
- **Noisy / real-world tabular data**: Moving beyond noiseless synthetic piecewise-linear teachers to see how bundle extraction and pre-edit conflict warnings behave under real data noise and approximation error.
- **Smooth non-ReLU activations (e.g., GELU / SiLU)**: Testing how far approximate semantic units and domain-scoped guarantees hold when exact hinge boundaries no longer exist.
- **Deeper (3+ layer) compositional structures & library separation**: Exploring how non-unique multi-layer decomposition and region growth behave with depth, while separating reusable numerical primitives cleanly between Quantelia and Nerune.

Posting this as a progress log for the issue — any thoughts or critiques on the protocol or assumptions are always welcome whenever convenient.
