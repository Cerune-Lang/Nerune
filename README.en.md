# Nerune

[日本語](README.md) | English

Nerune is an experimental machine learning library for [Cerune](https://github.com/Cerune-Lang/Cerune) and a research project on bidirectional compilation via **Model Semantic IR**.

The project is still at an early stage and develops two tracks in parallel while preserving its role as a machine learning library connected through a shared model representation:

1. **Nerune Library (ML library)**: tensor computation, neural network layers, autograd, optimizers, and training workflows.
2. **Model Semantic IR & Bidirectional Compiler (research & prototype)**: intermediate representations that let both humans and AI inspect, edit, and verify trained models, together with bidirectional experiments across `Cerune HIR ⇄ Model Semantic IR ⇄ neural networks`.

---

## Role in the Ecosystem

Nerune assumes the following separation of responsibilities across the Cerune ecosystem (see [architecture and dual roadmap (Japanese)](docs/architecture-and-roadmap.ja.md)):

| Project | Responsibility |
| --- | --- |
| [Cerune](https://github.com/Cerune-Lang/Cerune) | General-purpose language, frontend, HIR/MIR, executors, observation infrastructure |
| [Quantelia](https://github.com/Cerune-Lang/Quantelia) | ML-independent general numerics, tensors, linear algebra, interval arithmetic, error tiers |
| **Nerune** | Machine learning library (models & training) plus Model Semantic IR, bidirectional compiler, verification, and experiments |

---

## Current Status and Layout

| Area | Current Status | Location |
| --- | --- | --- |
| **Cerune implementation (Library / IR v2)** | Tensors, `src/autograd/tape.ceru` (general computation-graph Tape AD), `src/nn/` (`Identity`/`ReLU`/`Softplus`/`SiLU`/`GELU`, `DenseLayer`, `freeze_mask`, multi-layer `MLPModel`, explicit backward), `src/train/` (explicit-state PRNG, MSE, Softmax/CE/BCE, SGD/Adam), and Model Semantic IR v2 verified across all 4 Cerune execution routes | `src/`, `examples/`, `vendor/quantelia/` |
| **Model Semantic IR research (Phases 1–5c)** | Experiments on 1–4 layer MLPs (ReLU / Softplus / GELU / SiLU) and synthetic benchmarks, critical audit & control experiments, 29 regression tests, and a 10-document technical guide (Japanese) | [experiments/model_semantic_ir](experiments/model_semantic_ir/README.md), [docs/guide](docs/guide/README.ja.md) |
| **Bidirectional compiler & Nerune IR (NEIR / `.neir`)** | Links real `cerune-lang` HIR (`ir::Program`) ⇄ standalone `.neir` (`nerune-neir-v1` Parser/Printer/Verifier/Interpreter, 12-subcommand `nerune-neir` CLI, 8 JSON Schemas) ⇄ 1-layer, 2-layer nested-ReLU, 3-layer `DeepReLUMLP`, and error-bounded `SmoothMLP`, SHA-256 hash-bound 15-file observation bundles & `replay`, and zero-Python Nerune-trained roundtrip across all 4 Cerune routes (14 integration tests) | [experiments/bidirectional_compiler](experiments/bidirectional_compiler/README.md), [NEIR Spec (Japanese)](docs/neir-specification.ja.md), [schemas/](schemas/neir.v1.schema.json) |
| **Lean 4 formal verification & TorchLean audit** | Standalone zero-dependency Lean 4.36.0 suite proving 18 universal theorems and 3 machine-checked counterexamples (zero `sorryAx`, zero custom axioms), source-verified TorchLean / FloatLib conversion-boundary audit, critical audit of existing code (2 bugs fixed + executable FP64 counterexample), and 5 explicitly tracked open proof obligations | [experiments/formal_verification](experiments/formal_verification/README.md), [Design Doc (Japanese)](docs/torchlean-formal-verification.ja.md) |
| **Not yet implemented / unverified** | >=3-layer nested HIR→NN lowering, multi-output HIR lowering, higher-rank tensor Tape AD, Mathlib transcendental / `FloatLib Binary 11 52` certificates, and applicability to general deep architectures (Attention/Normalization) or real-world datasets | [Limitations & open questions (Japanese)](docs/guide/09-limitations-and-open-questions.ja.md) |

The current APIs and internal representations are provisional and may evolve together with Cerune and Quantelia.

---

## Try It

Run any component from the repository root depending on what you want to explore:

```sh
# 1. Cerune examples for tensors, MLP inference, native Adam training, and IR v2 (requires Cerune)
cerune run examples/basic_tensor.ceru
cerune run examples/mlp_inference.ceru
cerune run examples/mlp_train.ceru
cerune run examples/deep_and_smooth_mlp.ceru
cerune run examples/tape_and_classification.ceru
cerune run examples/model_semantic_ir_v2.ceru

# 2. Minimal bidirectional compiler harness & Nerune IR (NEIR) CLI (requires Rust 1.98.0)
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-bidir-exp
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- \
  replay experiments/bidirectional_compiler/observations_neir_v1/S1_roundtrip_direct_patch

# 3. Python experiment regression tests and walkthrough tutorial (requires numpy / scipy)
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
python experiments/model_semantic_ir/tutorial_walkthrough.py

# 4. Standalone Lean 4 formal verification, axiom audit & observation bundle (requires Lean 4.36.0)
lake --dir experiments/formal_verification build
python experiments/formal_verification/run_audit.py
```

When using a development build of Cerune, replace `cerune` with the command appropriate for your environment, such as `cargo run --quiet --`.

---

## Documentation Entry Points

- **[Architecture, Responsibilities & Dual Roadmap (Japanese)](docs/architecture-and-roadmap.ja.md)**
- **[Nerune IR (NEIR / `.neir`) Specification, JSON Schemas & Observation Bundles (Japanese)](docs/neir-specification.ja.md)**
- **[TorchLean Audit, Conversion Boundaries & Formal Verification Design (Japanese)](docs/torchlean-formal-verification.ja.md)** / **[Lean 4 Verification README (Japanese)](experiments/formal_verification/README.md)**
- **[Model Semantic IR Technical Guide, Phases 1–5c (Japanese)](docs/guide/README.ja.md)**
- **[Minimal Bidirectional Compiler Harness README (Japanese)](experiments/bidirectional_compiler/README.md)**
- **[Phase 1–5c Experiment Code & Observations](experiments/model_semantic_ir/README.md)**
- **[Design Notes Index (`docs/`)](docs/README.md)** / **[Research Questions (Issue #1)](https://github.com/Cerune-Lang/Nerune/issues/1)**

---

## Citation

If you use Nerune or its Model Semantic IR research artifacts, see [CITATION.cff](CITATION.cff). GitHub's "Cite this repository" provides citation formats.

For reproducibility, include the exact Git commit SHA or release version used. This is a research software citation, not a claim of a peer-reviewed publication or an assigned DOI. A release archive and DOI may be considered in the future.

[References and related work](REFERENCES.md) / [Acknowledgments and AI disclosure](ACKNOWLEDGMENTS.md) / [Contributing](CONTRIBUTING.md)

## License

Nerune is dual-licensed under either the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), at your option (`MIT OR Apache-2.0`). You may choose either license; you do not need to comply with both.

[License overview](LICENSE) / [NOTICE](NOTICE)

Previously granted license permissions remain in effect. External dependencies remain subject to their own licenses.
