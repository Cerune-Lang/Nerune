# Nerune

[日本語](README.md) | English

Nerune is an experimental machine learning library for [Cerune](https://github.com/Cerune-Lang/Cerune), together with **Nerune IR (NEIR / `.neir`)** — a standalone intermediate representation concretizing the **Model Semantic IR** research concept — and a bidirectional compiler & formal verification workbench.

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

## Current Structure & Status

| Area | Implemented & Verified Scope | Location |
| --- | --- | --- |
| **Nerune Library** (Cerune) | Tensors, general Tape AD (`src/autograd/tape.ceru`), `Identity`/`ReLU`/`Softplus`/`SiLU`/`GELU`, multi-layer `MLPModel` & `freeze_mask`, explicit-state PRNG, MSE, Softmax/CE/BCE, SGD/Adam (cross-checked across all 4 Cerune execution routes) | `src/`, `examples/`, `vendor/quantelia/` |
| **Nerune IR (NEIR / `.neir`) & Schemas** | `nerune-neir-v1` (`cpwl_1layer`) and `nerune-neir-v2` (multi-output `cpwl_multi_output`, residual/concat multi-layer `cpwl_deep_dag`, smooth `smooth_hybrid`), 9 purpose-separated JSON Schemas (Draft 2020-12), Parser / Printer / Verifier / bias-first standalone Interpreter, 13-subcommand `nerune-neir` CLI, SHA-256 hash-bound 15-file observation bundles & `replay`, lossless legacy migration | [NEIR Spec (Japanese)](docs/neir-specification.ja.md), [schemas/](schemas/neir.v2.schema.json) |
| **Nerune Compiler** (Rust) | Real `cerune-lang` HIR ⇄ `.neir` ⇄ 1-layer, 2-layer nested-ReLU, 3-layer `DeepReLUMLP`, and error-bounded `SmoothMLP`, 7 explicit failure categories, zero-Python training → partial compilation → Cerune 4-route inference (14 integration tests) | [experiments/bidirectional_compiler](experiments/bidirectional_compiler/README.md) |
| **Nerune Verification** (Lean 4.36.0) | Zero-dependency Lean 4 suite proving **18 universal theorems + 3 machine-checked counterexamples** (zero `sorryAx`, zero custom axioms), source-verified TorchLean / FloatLib conversion-boundary audit, critical code audit, and Rust⇄Python⇄Lean interchange checks | [experiments/formal_verification](experiments/formal_verification/README.md), [TorchLean Design (Japanese)](docs/torchlean-formal-verification.ja.md) |
| **Model Semantic IR Research** (Python) | Phases 1–5c (1–4 layer MLPs, control experiments, critical audits), independent Python NEIR verifier & 32 automated tests, and a 10-document technical guide (Japanese) | [experiments/model_semantic_ir](experiments/model_semantic_ir/README.md), [docs/guide](docs/guide/README.ja.md) |

### Explicitly Unimplemented / Unproven Scope

- **Not yet implemented**: `tensor_graph` `.neir` encoding (Attention / LayerNorm / Conv / stochastic ops for VAE, GAN, Diffusion, and Transformer), $\ge 3$-layer nested HIR→NN lowering, higher-rank tensor Tape AD, and real-world datasets (unsupported `ir_kind` / schemas are rejected explicitly rather than silently approximated).
- **Open proof obligations**: full Cerune HIR/Source semantics ↔ NEIR (`OPEN-1`), Mathlib transcendental & derivative instantiations (`OPEN-2`), `FloatLib Binary 11 52` IEEE-754 `f64` roundoff proofs (`OPEN-3`), universal 4-route `f64` equivalence (`OPEN-4`), $L \ge 2$ canonical extraction (`OPEN-5`), and formal Tape AD soundness (see [NEIR Spec (Japanese)](docs/neir-specification.ja.md) and [Limitations (Japanese)](docs/guide/09-limitations-and-open-questions.ja.md)).

APIs and internal representations are provisional and may evolve together with Cerune and Quantelia.

---

## Try It

Run any component from the repository root:

```sh
# 1. Nerune Library examples (requires Cerune)
cerune run examples/basic_tensor.ceru
cerune run examples/mlp_train.ceru
cerune run examples/tape_and_classification.ceru

# 2. Nerune Compiler & NEIR CLI (requires Rust 1.98.0)
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- \
  replay experiments/bidirectional_compiler/observations_neir_v1/S1_roundtrip_direct_patch

# 3. Nerune Verification (requires Lean 4.36.0)
(cd experiments/formal_verification && lake build)
python experiments/formal_verification/run_audit.py

# 4. Model Semantic IR Python experiments & NEIR interchange tests (requires numpy / scipy)
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
```

When using a development build of Cerune, replace `cerune` with the command appropriate for your environment (such as `cargo run --quiet --`).

---

## Documentation Entry Points

- **Architecture & Specifications**
  - [Architecture, Responsibilities & Dual Roadmap (Japanese)](docs/architecture-and-roadmap.ja.md)
  - [Nerune IR (NEIR / `.neir`) Specification, JSON Schemas & Observation Bundles (Japanese)](docs/neir-specification.ja.md)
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
