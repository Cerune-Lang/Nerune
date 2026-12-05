# Nerune

[日本語](README.md) | English

Nerune is an experimental **bidirectional neural high-level synthesis (Neural HLS)** and formal verification framework for [Cerune](https://github.com/Cerune-Lang/Cerune) based on **Model Semantic IR** and the standalone **Nerune IR (NEIR / `.neir`)** representation.

The project is organized into three pillars:

1. **Nerune Library**: ML library written in Cerune (tensors, layers, general computation-graph Tape AD, losses, optimizers, training).
2. **Nerune Compiler & Nerune IR (NEIR / `.neir`)**: standalone readable, verifiable, executable, and diffable `.neir` intermediate artifacts and bidirectional compilation / partial compilation across `Cerune Source / HIR ⇄ NEIR ⇄ neural networks`.
3. **Nerune Verification**: semantic preservation, pre-frozen $(E, I, B)$ edit contracts, error bounds, SHA-256 hash-bound observation bundles, and Lean 4 (`v4.36.0`) formal verification.

---

## Role in the Ecosystem

| Project | Responsibility |
| --- | --- |
| [Cerune](https://github.com/Cerune-Lang/Cerune) | General-purpose language, frontend, HIR (`.ceir`) / MIR / SSA / VM, language-side Lean verification & observation bundles |
| [Quantelia](https://github.com/Cerune-Lang/Quantelia) | ML-independent general numerics, tensors, linear algebra, elementary functions, interval arithmetic, error tiers |
| **Nerune** | **Nerune Library** (ML), **Nerune Compiler & NEIR** (`.neir`, bidirectional & partial compilation), **Nerune Verification** (contracts, formal proofs, experiments) |

See [Architecture, Responsibilities & Dual Roadmap (Japanese)](docs/architecture-and-roadmap.ja.md) for details.

---

## Software & Tools by Purpose (Which Tool Should I Use?)

This repository includes multiple applications, CLIs, and verification suites. Pick the tool matching your goal:

### 1. Visual IDE, Circuit Exploration & Interactive X-Ray Chat (GUI)
| Tool | Stack / Runtime | Purpose | Entry Point |
| --- | --- | --- | --- |
| **Nerune Studio** | Pure Rust (`egui`/`eframe`, Win/Mac/Linux native) | **All-in-one desktop IDE**: (1) live Source ⇄ 3-Tier IR (`.arir`/`.ciir`/`.opir`) ⇄ 2D geometry, weight heatmap & DAG, (2) T67 Neural Linker conflict verification, (3) 89M NABI 12-layer circuit map + Rust SHA-256 audit, (4) Chat & Live X-Ray (Dark/Light + UI zoom) | [tools/nerune_studio/](tools/nerune_studio/README.md) |
| **Nerune NABI Web Chat & X-Ray UI** | Python stdlib HTTP server + browser | Browser-based local chat with live NABI Latch attention (BOS/SET/RESET) & dead-lane fire diagnostics (`nerune_bundle_cli.py serve-ui`) | [`experiments/model_semantic_ir/nerune_chat_ui.py`](experiments/model_semantic_ir/nerune_chat_ui.py) |

### 2. Trained Model Forensics, NABI Skill Linking & Local Chat (CLI)
| Tool | Stack / Runtime | Purpose | Entry Point |
| --- | --- | --- | --- |
| **Nerune Bundle CLI** | Python + NumPy (no PyTorch required) | Unified CLI for `nerune-tiny-chat-bundle-v1` (89M etc.): `inspect` (SHA-256 / KV-Cache parity), `audit` (CE12 shortcut audit), `scan-heads`, `comm-map`, `link-skill` / `link-phrase` / `link-pipeline` / `link-manifest` / `unlink-*`, `verify-skills`, `chat`, `serve-ui` | [`experiments/model_semantic_ir/nerune_bundle_cli.py`](experiments/model_semantic_ir/nerune_bundle_cli.py) |
| **NABI Communication Map Analyzer** | Python + NumPy | Weight-only head-to-head Q/K/V coupling, RW-PCA emergent used registers, $G_{\text{NABI}}$ free register extraction, and causal subspace ablation | [`experiments/model_semantic_ir/nabi_comm_map.py`](experiments/model_semantic_ir/nabi_comm_map.py) |
| **Unlinked Stress Auditor** | Python + NumPy | All-decode-step zero-fire & PPL regression audit across hard negatives, general prompts, and long passages | [`experiments/model_semantic_ir/audit_unlinked_stress.py`](experiments/model_semantic_ir/audit_unlinked_stress.py) |

### 3. GPU Pretraining & Multi-Turn Chat SFT (Google Colab)
| Tool | Stack / Runtime | Purpose | Entry Point |
| --- | --- | --- | --- |
| **Colab GPU Training Bridge** | PyTorch (Colab T4 / L4 / A100) | Japanese Causal LM pretraining (Stage 1/2) & Prefix-Sliced multi-turn SFT upgrade from existing `.zip` bundles (Stage 2.5), exporting locally compatible `nerune-tiny-chat-bundle-v1` `.zip` archives | [`colab/nerune_colab_train.ipynb`](colab/nerune_colab_train.ipynb) / [`colab/nerune_colab_train.py`](colab/nerune_colab_train.py) |

### 4. Bidirectional Compilation, T67 Linking & Independent Bundle Audit (Rust CLI)
| Tool | Stack / Runtime | Purpose | Entry Point |
| --- | --- | --- | --- |
| **Nerune Compiler & `nerune-neir` CLI** | Rust 1.98.0 (21 subcommands) | Bidirectional Cerune HIR ⇄ `.arir`/`.ciir`/`.opir`/`.neir` ⇄ NN compilation, `verify-tiers`, T67 Neural Linker (`link`), independent Pure Rust 89M SHA-256 audit (`inspect-chat-bundle`), observation `replay` | [experiments/bidirectional_compiler/](experiments/bidirectional_compiler/README.md) |

### 5. Running ML & NABI Circuits in Cerune
| Tool | Stack / Runtime | Purpose | Entry Point |
| --- | --- | --- | --- |
| **Nerune Library (Cerune) & CI Parity** | Cerune 4 routes (IR/MIR/SSA/VM) | Pure Cerune tensors, autograd, Transformers & NABI Latch (`src/nn/nabi_latch.ceru`) verified byte-for-byte across 16 examples | `src/` / `examples/` / [`scripts/verify_ci.py`](scripts/verify_ci.py) |

### 6. Formal Proofs & Phase 1–11 Research Experiments
| Tool | Stack / Runtime | Purpose | Entry Point |
| --- | --- | --- | --- |
| **Nerune Formal Verification** | Lean 4.36.0 (zero external deps) | Kernel verification of 76 universal theorems (T1–T72) + 12 counterexamples (CE1–CE12) = 88 declarations, axiom audit, and IEEE-754 `f64` counterexamples | [experiments/formal_verification/](experiments/formal_verification/README.md) |
| **Model Semantic IR Experiment Suite** | Python + NumPy / SciPy | Phase 1–11h standalone experiment scripts (`run_phase*.py`: DAS causal abstraction, smooth activations, VAE/GAN/Diffusion, cross-tokenizer SEC, etc.) + 88 automated tests | [experiments/model_semantic_ir/](experiments/model_semantic_ir/README.md) |

---

## Current Structure & Status

| Area | Implemented & Verified Scope | Location |
| --- | --- | --- |
| **Nerune Library** (Cerune) | Tensors, Tensor-level AD (`src/autograd/tensor_ad.ceru`) & scalar Tape AD, `Identity`/`ReLU`/`Softplus`/`SiLU`/`GELU`, `LayerNorm`/`RMSNorm`/`ScaledDotProductAttention`/`CausalScaledDotProductAttention`, Pre-Norm Transformer Block, VAE, GAN, Diffusion (DDPM/DDIM), Multi-Layer Causal LM, **variable `n_heads` / `d_ff` BOS-Sink Latch / SR-Latch / BOS-Clock (`src/nn/nabi_latch.ceru`)**, `std:string`-native UTF-8 Byte/BPE Tokenizer (`src/tokenizer.ceru`) + KV-Cache `string -> string` autoregressive generation (`src/nn/tiny_chat_lm.ceru`), explicit-state PRNG (Park-Miller + Box-Muller), MSE, Softmax/CE/BCE, SGD/Adam (**16 examples verified byte-for-byte identical across all 4 Cerune routes**) | `src/`, `examples/`, `vendor/quantelia/` |
| **Nerune IR (NEIR / `.neir`) & Schemas** | `nerune-neir-v1` (`cpwl_1layer`) and `nerune-neir-v2` (`cpwl_multi_output`, `cpwl_deep_dag`, `smooth_hybrid`, and statically shaped `tensor_graph` with `memory_budget_bytes` contracts), **3-tier dedicated text IR (S2 `.arir` / S1 `.ciir` / S0 `.opir`: [examples/ir/](examples/ir/README.md))**, `nerune-tok-v1` tokenizer spec & NABI/ANI `nerune-tiny-chat-bundle-v1` / `nerune-skill-manifest-v1` bundles, 11 purpose-separated JSON Schemas (Draft 2020-12), Parser / Printer / Verifier / bias-first standalone Interpreter, 21-subcommand `nerune-neir` CLI (including `emit-arir`, `emit-ciir`, `emit-opir`, `inspect-ir`, `verify-tiers`, `link`, `inspect-chat-bundle`), SHA-256 hash-bound observation bundles & `replay`, **3-language parity (`<= 1e-12` / exact SHA-256)** across Cerune ⇄ Rust ⇄ Python | [NEIR Spec (Japanese)](docs/neir-specification.ja.md), [schemas/](schemas/neir.v2.schema.json) |
| **Nerune Compiler** (Rust) | Real `cerune-lang` HIR ⇄ `.arir` / `.ciir` / `.opir` / `.neir` ⇄ 1-layer, 2-layer nested-ReLU, 3-layer `DeepReLUMLP`, error-bounded `SmoothMLP`, and NEIR v2 `tensor_graph`, **Semantic Allocator & Neural Linker** (`src/neural_linker.rs`, `src/neural_linker_experiments.rs`: independent Cerune module linking, orthogonal basis relocation, analytic $\ell_1$-Farkas / spherical Cauchy-Schwarz conflict detection, cross-layer `Export/Import` serial linking, dynamic deallocation/compaction), **NABI Bundle Independent Auditor (`src/nabi_bundle.rs`: `inspect-chat-bundle`)**, `nerune-tok-v1` Byte/BPE Tokenizer (exact SHA-256 parity with Python + multilingual PBT/fuzzing), 7 explicit failure categories, Issue #2 randomized PBT/fuzzing, resource cost estimation, zero-Python training → partial compilation → Cerune 4-route inference (**50 integration tests**: `bidirectional_tests` 8 + `neir_tests` 7 + `neir_v2_tests` 11 + `property_fuzz_tests` 6 + `tokenizer_tests` 3 + `neural_linker_tests` 7 + `neural_linker_frontiers_tests` 4 + `nerune_ir_3tier_tests` 2 + `nabi_bundle_tests` 2) | [experiments/bidirectional_compiler](experiments/bidirectional_compiler/README.md) |
| **Nerune Verification** (Lean 4.36.0) | Zero-dependency Lean 4 suite proving **76 universal theorems (T1–T72) + 12 machine-checked counterexamples (CE1–CE12) = 88/88 clean declarations** (zero `sorryAx`, zero custom axioms), integrated Neural HLS soundness (T47–T49), Tokenizer reversibility & BPE termination (T50–T53), KV-Cache/stop contracts (T54–T55), natural-language causal extraction / 4-layer partial re-synthesis / cross-tokenizer SEC / end-to-end NL Neural HLS (T56–T63), **Neural Linker / Semantic Allocation / analytic $\ell_1$-Farkas, spherical Cauchy-Schwarz, serial pipeline linking & NABI BOS-Sink Latch / Multi-Turn SR-Latch / BOS-Clock Recency SR-Latch (T64–T72)**, TorchLean / FloatLib audit, and Rust⇄Python⇄Lean interchange checks | [experiments/formal_verification](experiments/formal_verification/README.md), [TorchLean Design (Japanese)](docs/torchlean-formal-verification.ja.md) |
| **Model Semantic IR / Neural HLS Research** (Python) | **Phases 1–11h complete + Google Colab GPU Training Bridge** (MLPs, smooth activations, Transformer/VAE/GAN/Diffusion, trained multi-layer Causal LMs, Causal Abstraction & DAS, Neural HLS forward/reverse SEC/partial re-synthesis/rotated-basis transfer, UTF-8 Byte/BPE Tokenizers, persistent KV-Cache Tiny Chat, real-text causal extraction, 4-layer partial re-synthesis, cross-tokenizer SEC, 1.3M model forensics, integrated end-to-end NL Neural HLS pipeline, and PyTorch GPU training → local Nerune audit/chat CLI), independent Python NEIR verifier & **88 automated tests**, and a 10-document technical guide (Japanese) | [Colab GPU Bridge (Japanese)](docs/colab-gpu-training-bridge.ja.md), [Phase 11 Roadmap (Japanese)](docs/phase11-natural-language-neural-hls-roadmap.ja.md), [Cerune Requirements & Audit (Japanese)](docs/phase11-cerune-requirements-and-audit.ja.md) |

### Explicitly Unimplemented / Unproven Scope

- **Not yet implemented**: $\ge 3$-layer nested HIR→NN lowering, Conv / higher-rank ($\ge 3$D) tensor AD, large-scale real-world corpora, and Cerune-side GPU Compute Target implementation (Phase 8a/8b benchmarks show CPU `f64` is fast enough at current scales and Cerune VM overhead is the primary bottleneck; GPU Go criteria defined at `T >= 512, d >= 512`). Unsupported `ir_kind` / schemas are rejected explicitly rather than silently approximated.
- **Open proof obligations**: full Cerune HIR/Source semantics ↔ NEIR (`OPEN-1`), Mathlib transcendental & derivative instantiations (`OPEN-2`), `FloatLib Binary 11 52` IEEE-754 `f64` roundoff proofs (`OPEN-3`), universal 4-route `f64` equivalence (`OPEN-4`), $L \ge 2$ canonical extraction (`OPEN-5`), host-language RFC 3629 UTF-8 refinement (`OPEN-6`), and formal AD soundness (see [Phase 11 Requirements & Audit (Japanese)](docs/phase11-cerune-requirements-and-audit.ja.md), [Research Summary (Japanese)](docs/research-summary-phase1-to-8b.ja.md), [NEIR Spec (Japanese)](docs/neir-specification.ja.md), and [Limitations (Japanese)](docs/guide/09-limitations-and-open-questions.ja.md)).

APIs and internal representations are provisional and may evolve together with Cerune and Quantelia.

---

## Try It

Run any component from the repository root.

### Pre-Trained 89M Model Bundles (Complete 12-Model Suite for Reproducibility & Chat)

To enable exact reproducibility, local auditing, and NABI X-Ray chat without bloating Git history, **all 12 verified 89M model bundles** (base models, NABI/ANI progression stages, 100-skill scaling benchmarks, and multi-turn SFT models) are published on **GitHub Releases ([`models-v0.1.0`](https://github.com/Cerune-Lang/Nerune/releases/tag/models-v0.1.0))** with SHA-256 checksums:

| Archive | Description | Size |
| --- | --- | ---: |
| `Nerune-89M-JA-Multi-Turn-v0.1.0.zip` | Multi-Turn Chat SFT 89M base model (Colab T4; `val_ppl=8.65`, prose PPL `18.61`) | 326.1 MB |
| `Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip` | Ready-to-chat bundle with 5-stage NABI Recency SR-Latch (Nerune self-intro, Cerune intro, Oda Nobunaga) | 327.6 MB |
| `Nerune-89M-JA-v0.1.0.zip` | Original 88.7M Japanese Causal LM (Colab L4; baseline for all NABI/ANI experiments) | 326.1 MB |
| `Nerune-89M-JA-v0.1.0-{linked,pipeline,latched,srlatch,recency}.zip` | 5 NABI progression bundles on `v0.1.0` (phrase link → 2-stage pipeline → BOS-Sink latch → SR-Latch → 5-stage Recency) | 374–376 MB each |
| `Nerune-89M-JA-v0.1.0-{scale-10,scale-50,scale-100,srlatch-scale-100}.zip` | 4 scalability bundles (10 / 50 / 100 skills & 100-skill × SR-Latch 2-head auto-sharding) | 372–387 MB each |
| `SHA256SUMS.txt` | Exact SHA-256 checksums for all 12 archives | — |

```sh
# Download a single bundle (e.g., Multi-Turn Recency + checksums)
gh release download models-v0.1.0 --repo Cerune-Lang/Nerune \
  --pattern "Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip" --pattern "SHA256SUMS.txt" --dir artifacts/models

# Or download ALL 12 bundles + verify SHA-256 (~4.4 GB total)
gh release download models-v0.1.0 --repo Cerune-Lang/Nerune --dir artifacts/models
(cd artifacts/models && sha256sum -c SHA256SUMS.txt)
```

### Component Commands

```sh
# 1. Nerune Studio (Pure Rust native desktop IDE & visualizer)
cargo run --release --manifest-path tools/nerune_studio/Cargo.toml

# 2. Nerune Bundle CLI & Web Chat X-Ray UI (for local .zip / unpacked model bundles)
python experiments/model_semantic_ir/nerune_bundle_cli.py inspect path/to/bundle.zip
python experiments/model_semantic_ir/nerune_bundle_cli.py serve-ui path/to/bundle_dir

# 3. Nerune Library examples (requires Cerune)
cerune run examples/basic_tensor.ceru
cerune run examples/mlp_train.ceru
cerune run examples/tape_and_classification.ceru

# 4. Nerune Compiler & NEIR CLI (requires Rust 1.98.0)
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- \
  replay experiments/bidirectional_compiler/observations_neir_v1/S1_roundtrip_direct_patch

# 5. Nerune Verification (requires Lean 4.36.0)
(cd experiments/formal_verification && lake build)
python experiments/formal_verification/run_audit.py

# 6. Model Semantic IR Python experiments & NEIR interchange tests (requires numpy / scipy)
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
```

When using a development build of Cerune, replace `cerune` with the command appropriate for your environment (such as `cargo run --quiet --`).

---

## Documentation Entry Points

- **Architecture, Specifications & Summary**
  - **[Model Semantics Discovery via Neural Internal Semantic Differential Testing — Research Plan & Audit (Japanese)](docs/neural-linker-standard-specimen-research-plan.ja.md)**
  - **[Neural ABI (NABI) & Application Neural Interface (ANI) Specification & Architecture (Japanese)](docs/nabi-ani-specification.ja.md)** / **[88.7M Model Forensics & Neural Linker Report (Japanese)](docs/nobunaga-89m-model-forensics-and-linking.ja.md)**
  - **[Bidirectional Neural HLS (Japanese)](docs/neural-hls.ja.md)** / **[Formal Model (Japanese)](docs/neural-hls-formal-model.ja.md)** / **[Roadmap Phase 10a–10h (Japanese)](docs/neural-hls-roadmap.ja.md)**
  - **[Research & Engineering Summary, Phases 1–8b (Japanese)](docs/research-summary-phase1-to-8b.ja.md)**
  - **[NEIR Formal Semantics (Japanese)](docs/neir-formal-semantics.ja.md)** / **[Semantics, Bidirectionality & Impossibility Taxonomy (Japanese)](docs/semantics-and-bidirectionality-taxonomy.ja.md)**
  - [Phase 8a/8b Scaling Benchmark & GPU Assessment (Japanese)](docs/phase8a-causal-transformer-scaling-and-gpu-assessment.ja.md)
  - [Architecture, Responsibilities & Dual Roadmap (Japanese)](docs/architecture-and-roadmap.ja.md)
  - [Nerune IR (NEIR / `.neir`) Specification, JSON Schemas & Observation Bundles (Japanese)](docs/neir-specification.ja.md)
  - [Cerune Generic GPU Compute Target Design (Japanese)](docs/cerune-gpu-compute-target-design.ja.md)
  - [Design Notes Index (`docs/`)](docs/README.md) / [Research Questions (Issue #1)](https://github.com/Cerune-Lang/Nerune/issues/1)
- **Formal Verification & Audits**
  - [TorchLean Audit, Conversion Boundaries & Formal Verification Design (Japanese)](docs/torchlean-formal-verification.ja.md)
  - [Standalone Lean 4 Verification README (Japanese)](experiments/formal_verification/README.md)
- **Research Guide & Experiments**
  - [Model Semantic IR Technical Guide, Phases 1–5c (Japanese)](docs/guide/README.ja.md)
  - [Minimal Bidirectional Compiler Harness README (Japanese)](experiments/bidirectional_compiler/README.md)
  - [Phase 1–5c Python Experiments & Observations](experiments/model_semantic_ir/README.md)

---

## Citation

If you use Nerune, NEIR, or Model Semantic IR artifacts in research, see [CITATION.cff](CITATION.cff). For reproducibility, include the exact Git commit SHA or release version used (this is a research software citation, not a claim of peer-reviewed publication or an assigned DOI).

[References and related work](REFERENCES.md) / [Acknowledgments and AI disclosure](ACKNOWLEDGMENTS.md) / [Contributing](CONTRIBUTING.md)

## License

Nerune is dual-licensed under either the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), at your option (`MIT OR Apache-2.0`).

[License overview](LICENSE) / [NOTICE](NOTICE)

Previously granted license permissions remain in effect. External dependencies remain subject to their own licenses.
