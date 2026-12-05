# Nerune

[日本語](README.md) | English

**Nerune** is an experimental machine learning library for [Cerune](https://github.com/Cerune-Lang/Cerune) and a research framework for **bidirectional conversion between programs and neural networks, internal circuit analysis, non-destructive module linking, and formal verification**.

> This repository is an active research codebase. Detailed specifications, verification logs, and known limitations are indexed in the **[Documentation Index (`docs/README.md`)](docs/README.md)**.

---

## Tools by Purpose

| Goal | Tool | Location |
| --- | --- | --- |
| **Inspect IR, circuits & live chat internals (GUI)** | **Nerune Studio** (Pure Rust native desktop IDE) | [`tools/nerune_studio/`](tools/nerune_studio/README.md) |
| **Audit, link modules & chat with 89M models (CLI / Web UI)** | **Bundle CLI & Browser Chat UI** (Python + NumPy) | [`experiments/model_semantic_ir/`](experiments/model_semantic_ir/README.md) |
| **Train / fine-tune Japanese models on Colab GPUs** | **Colab GPU Training Notebook** (PyTorch T4/L4/A100) | [`colab/nerune_colab_train.ipynb`](colab/nerune_colab_train.ipynb) |
| **Convert, link & audit Source ⇄ IR ⇄ NN (CLI)** | **Bidirectional Compiler & CLI** (Rust) | [`experiments/bidirectional_compiler/`](experiments/bidirectional_compiler/README.md) |
| **Run ML models directly in Cerune** | **Nerune Library** (verified across 4 Cerune execution routes) | `src/`, `examples/` |
| **Machine-check structural theorems & counterexamples** | **Lean 4 Formal Verification Suite** (Lean 4.36.0) | [`experiments/formal_verification/`](experiments/formal_verification/README.md) |

---

## Quick Start

### 1. Launch Nerune Studio (Native Desktop GUI)
```sh
cargo run --release --manifest-path tools/nerune_studio/Cargo.toml
```

### 2. Download a Pre-Trained 89M Model & Chat Locally (No PyTorch Needed)
All 12 verified 89M bundles + `SHA256SUMS.txt` are published on **GitHub Releases ([`models-v0.1.0`](https://github.com/Cerune-Lang/Nerune/releases/tag/models-v0.1.0))**.

```sh
# Download the multi-turn model with stateful linked skills (omit --pattern for all 12 models)
gh release download models-v0.1.0 --repo Cerune-Lang/Nerune \
  --pattern "Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip" --dir artifacts/models

# Start interactive local chat
python experiments/model_semantic_ir/nerune_bundle_cli.py chat \
  artifacts/models/Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip --fast-f32 --stream
```

### 3. Run Verification Suites
```sh
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
(cd experiments/formal_verification && lake build)
```

---

## Ecosystem

- **[Cerune](https://github.com/Cerune-Lang/Cerune)**: General-purpose programming language, compiler & runtime
- **[Quantelia](https://github.com/Cerune-Lang/Quantelia)**: ML-independent deterministic `f64` numerics & linear algebra
- **Nerune**: ML library, bidirectional compiler, non-destructive module linking for trained models, and Lean 4 formal verification

---

## Key Documentation

- **[Documentation Index (`docs/README.md`)](docs/README.md)** — full categorized map of specs, reports, guides & snapshots
- **[Active Research Plan: Model Semantics Discovery via Neural Internal Semantic Differential Testing (Japanese)](docs/neural-linker-standard-specimen-research-plan.ja.md)**
- **[Residual-Stream Linking & Skill Interface Specification (Japanese)](docs/nabi-ani-specification.ja.md)** / **[88.7M Japanese Model Forensics & Linking Report (Japanese)](docs/nobunaga-89m-model-forensics-and-linking.ja.md)**
- **[Intermediate Representation (`.neir`) Specification (Japanese)](docs/neir-specification.ja.md)** / **[Semantics & Reproducibility Boundaries (Japanese)](docs/semantics-and-bidirectionality-taxonomy.ja.md)** / **[Colab GPU Training Bridge (Japanese)](docs/colab-gpu-training-bridge.ja.md)**
- **[Technical Guide, Phases 1–5c (Japanese)](docs/guide/README.ja.md)** / [Research Questions (Issue #1)](https://github.com/Cerune-Lang/Nerune/issues/1)

---

## Citation & License

- Citation: [CITATION.cff](CITATION.cff) / [References](REFERENCES.md) / [Acknowledgments & AI Disclosure](ACKNOWLEDGMENTS.md) / [Contributing](CONTRIBUTING.md)
- License: Dual-licensed under [MIT License](LICENSE-MIT) or [Apache License 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`) — [LICENSE](LICENSE) / [NOTICE](NOTICE)
