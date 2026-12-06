# Nerune

[日本語](README.md) | English

Nerune is an experimental machine learning library for [Cerune](https://github.com/Cerune-Lang/Cerune) and a research codebase studying internal circuit analysis, non-destructive module linking in trained neural networks, and bidirectional conversion between programs and networks.

---

## Empirical Summary (Results & Counterexamples)

### Observed Results
- On small piecewise-linear (ReLU) MLPs, conversions between Cerune source, intermediate representations, and weights—along with local edits via unused hidden units—preserve a pre-frozen invariance region $I$ with zero error (or within `f64` roundoff).
- On 2-layer randomly initialized Causal Transformers, correlational linear probing fails to distinguish memorized lookup models from generalizing ones, whereas orthogonal subspace interchange intervention (DAS, Geiger et al. 2024) reaches 98.4% unseen cross-key agreement on the generalizing model and rejects the memorized model.
- On 88.7M 12-layer Japanese Transformers (`Nerune-89M-JA-v0.1.0` and the multi-turn fine-tuned `Multi-Turn-v0.1.0`), adding heads and stateful circuits into unused FFN slots and low-reader-energy residual subspaces (582 of 768 dimensions; small non-zero eigenvalues, not a strict zero-interference null space) leaves base weights unmodified, produces 0 dead-unit fires on unlinked stress prompts (10-passage prose PPL: `18.6100 -> 18.6173`), and demonstrates turn-boundary reset behavior.

### Observed Counterexamples & Limitations
- Units certified inactive in-domain (ID) can reactivate out-of-domain (OOD), and zero-margin `f64` checks fail under floating-point rounding.
- Pre-Norm LayerNorm ($\varepsilon > 0$) couples coordinates across the residual stream, causing cross-coordinate / cross-vocab leakage under large-amplitude activations or downstream of final LayerNorm.
- Local edits in intermediate layers of multi-layer Causal Transformers propagate to future token positions through downstream attention (while past positions remain protected by the causal mask).
- In 89M multi-turn trials, long repetitive base-model responses in Turn 2 caused the Turn 3 detector to drift outside its single-prototype threshold; in 1 of 30 hard negatives, a `0.007` logit shift altered a greedy tie-break despite 0 dead-unit fires.
- On a third-party model (`openai-community/gpt2`, rev `607a30d7`), zero-init unused FFN expansion (`diff = 0.0`) and sharpness-scaled single-unit GELU steering (`28/28` unlinked match, $\Delta\text{PPL}=0.0$) held, whereas weight-only low-reader-energy subspace ablation collapsed (`PPL 60.82 -> 3,416`) due to outlier anchor dimensions carrying 50.1% of residual activation energy, and both naive ReLU porting (`25%` match) and L6→L11 transport (`cosine 0.37–0.45`) failed (details: [GPT-2 Small Third-Party Audit Report (Japanese)](docs/gpt2-small-third-party-audit.ja.md)).
- Canonical reverse extraction for general multi-layer ($L \ge 2$) networks and large-scale real-world generalization remain open problems.

---

## Separating Known Mathematics from Repository Contributions

- Known mathematical / architectural properties: ReLU permutation and positive-scaling symmetries, attention $GL(d)$ gauge invariance, interval bound propagation (IBP), Farkas' lemma / Cauchy-Schwarz non-overlap bounds, and LayerNorm coordinate coupling are established results. The Lean 4 files do not claim new mathematical theorems; they machine-check that these assumptions fit together consistently over an abstract ordered field and verify concrete failure counterexamples.
- Gap between abstract proofs and real-model guarantees: the Lean 4 results hold under abstract model assumptions and do not directly prove `float32`/`float64` roundoff bounds, residual coupling in non-zero-eigenvalue low-energy subspaces, or out-of-distribution behavior on real 89M weights. Real-model behavior is reported separately as finite empirical audits.
- Contributions of this codebase: combining these properties into reproducible Cerune / Rust / Python implementations for conversion, auditing, and non-destructive linking, together with empirical measurements and failure cases on 89M Japanese models.

---

## Concrete Differences from Prior Work

| Prior Work | Shared Ground | Specific Difference & Nerune's Limitation |
| --- | --- | --- |
| Tracr (Lindner et al., 2023) | Compiles programs into Transformer weights with known ground-truth circuits | Tracr compiles whole toy models from scratch. Nerune embeds artificial circuits into unused slots of naturally trained models without mutating base weights, though the added circuits remain more sparse/orthogonal than natural weights. |
| InterpBench / SIIT (Gupta et al., 2024) | Uses known causal circuits as ground truth for evaluating interpretability methods | SIIT embeds circuits via gradient training, yielding more realistic weight statistics. Nerune allows gradient-free attach/detach and 3-way controls (base / linked / disabled), at the cost of stronger synthetic-circuit artifacts. |
| DAS / MIB / RAVEL (Geiger 2024, Huang 2024, Mueller 2025) | Evaluates internal mechanisms via causal interchange intervention (IIA) | These focus on localization and evaluation methods. Nerune uses them as analyzers and plans to calibrate them by comparing co-resident artificial and natural circuits. |
| Talking Heads / Communication Map (Merullo 2024, Wang 2026) | Extracts low-rank inter-layer communication subspaces from weights | Nerune additionally uses the complementary low-reader-energy subspace as a transport channel for linked circuits and measures causal ablation differences on 2D subspaces. |

---

## Tools by Purpose

| Purpose | Tool | Location |
| --- | --- | --- |
| Visual IDE for IR, circuits & live chat internals | Nerune Studio (Rust desktop IDE; 89M chat inference invokes local Python/NumPy worker) | [`tools/nerune_studio/`](tools/nerune_studio/README.md) |
| Audit, link modules & chat with 89M models | Bundle CLI & browser chat UI (Python + NumPy) | [`experiments/model_semantic_ir/`](experiments/model_semantic_ir/README.md) |
| Train / fine-tune Japanese models on Colab GPUs | Colab GPU training notebook (PyTorch T4/L4/A100) | [`colab/nerune_colab_train.ipynb`](colab/nerune_colab_train.ipynb) |
| Convert, link & audit Source ⇄ IR ⇄ NN | Bidirectional compiler & CLI (Rust) | [`experiments/bidirectional_compiler/`](experiments/bidirectional_compiler/README.md) |
| Run ML models directly in Cerune | Nerune Library (4 Cerune execution routes) | `src/`, `examples/` |
| Machine-check structural contracts & counterexamples | Lean 4 verification package (Lean 4.36.0) | [`experiments/formal_verification/`](experiments/formal_verification/README.md) |

---

## Quick Start

```sh
# 1. Launch Nerune Studio (GUI)
cargo run --release --manifest-path tools/nerune_studio/Cargo.toml

# 2. Download a published 89M bundle & chat locally (all 12 models on GitHub Releases models-v0.1.0)
gh release download models-v0.1.0 --repo Cerune-Lang/Nerune \
  --pattern "Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip" --dir artifacts/models
python experiments/model_semantic_ir/nerune_bundle_cli.py chat \
  artifacts/models/Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip --fast-f32 --stream

# 3. Run reproducibility checks
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
(cd experiments/formal_verification && lake build)
```

---

## Ecosystem & Documentation

- Ecosystem: [Cerune](https://github.com/Cerune-Lang/Cerune) (language & runtime) / [Quantelia](https://github.com/Cerune-Lang/Quantelia) (ML-independent `f64` numerics) / Nerune (ML experiments, conversion & verification)
- Full documentation map: [docs/README.md](docs/README.md)
- Active research plan: [Model Semantics Discovery via Neural Internal Semantic Differential Testing (Japanese)](docs/neural-linker-standard-specimen-research-plan.ja.md)
- Key specs & reports: [Residual-Stream Linking Spec](docs/nabi-ani-specification.ja.md) / [88.7M Model Forensics & Linking Report](docs/nobunaga-89m-model-forensics-and-linking.ja.md) / [IR Spec](docs/neir-specification.ja.md) / [Colab GPU Bridge](docs/colab-gpu-training-bridge.ja.md) / [Published Models (`models-v0.1.0`)](https://github.com/Cerune-Lang/Nerune/releases/tag/models-v0.1.0)
- Citation & license: [CITATION.cff](CITATION.cff) / [REFERENCES.md](REFERENCES.md) / [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) / `MIT OR Apache-2.0` ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE), [NOTICE](NOTICE))
