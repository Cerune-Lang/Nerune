# Nerune

[日本語](README.md) | English

**Nerune** is an experimental ML library for [Cerune](https://github.com/Cerune-Lang/Cerune) and a research framework for bidirectional compilation, semantic analysis, non-destructive neural linking (NABI/ANI), and formal verification across **Source ⇄ Intermediate Representation (NEIR) ⇄ Neural Networks**.

> This repository is an active research codebase. Detailed specifications, benchmarks, proofs, and known limitations are indexed in the **[Documentation Index (`docs/README.md`)](docs/README.md)**.

---

## Tools by Purpose

| Goal | Tool | Location |
| --- | --- | --- |
| **Visual IDE, IR DAG, circuit map & X-Ray chat (GUI)** | **Nerune Studio** (Pure Rust native desktop app) | [`tools/nerune_studio/`](tools/nerune_studio/README.md) |
| **Audit, link skills & chat with 89M models (CLI / Web UI)** | **Nerune Bundle CLI & Web Chat UI** (Python + NumPy) | [`experiments/model_semantic_ir/`](experiments/model_semantic_ir/README.md) |
| **Train / fine-tune Japanese models on Colab GPUs** | **Colab GPU Training Bridge** (PyTorch T4/L4/A100) | [`colab/nerune_colab_train.ipynb`](colab/nerune_colab_train.ipynb) |
| **Bidirectional Source ⇄ 3-Tier IR ⇄ NN & audits (CLI)** | **Nerune Compiler & `nerune-neir` CLI** (Rust) | [`experiments/bidirectional_compiler/`](experiments/bidirectional_compiler/README.md) |
| **Run ML & NABI circuits directly in Cerune** | **Nerune Library** (verified across 4 Cerune routes) | `src/`, `examples/` |
| **Machine-check theorems & counterexamples** | **Nerune Formal Verification** (Lean 4.36.0) | [`experiments/formal_verification/`](experiments/formal_verification/README.md) |

---

## Quick Start

### 1. Launch Nerune Studio (Native Desktop GUI)
```sh
cargo run --release --manifest-path tools/nerune_studio/Cargo.toml
```

### 2. Download a Pre-Trained 89M Model & Chat Locally (No PyTorch Needed)
All 12 verified 89M bundles + `SHA256SUMS.txt` are published on **GitHub Releases ([`models-v0.1.0`](https://github.com/Cerune-Lang/Nerune/releases/tag/models-v0.1.0))**.

```sh
# Download the Multi-Turn + NABI Recency bundle (omit --pattern to download all 12 models)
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

- **[Cerune](https://github.com/Cerune-Lang/Cerune)**: General-purpose language & HIR/MIR/SSA/VM runtime
- **[Quantelia](https://github.com/Cerune-Lang/Quantelia)**: ML-independent deterministic `f64` numerics & linear algebra
- **Nerune**: ML library, bidirectional compiler & NEIR, Neural Linker (NABI/ANI), and Lean 4 formal verification

---

## Key Documentation

- **[Documentation Index (`docs/README.md`)](docs/README.md)** — full categorized map of specs, reports, guides & snapshots
- **[Active Research Plan: Model Semantics Discovery via Neural Internal Semantic Differential Testing (Japanese)](docs/neural-linker-standard-specimen-research-plan.ja.md)**
- **[NABI & ANI Specification (Japanese)](docs/nabi-ani-specification.ja.md)** / **[88.7M Model Forensics & Linking Report (Japanese)](docs/nobunaga-89m-model-forensics-and-linking.ja.md)**
- **[NEIR Specification (Japanese)](docs/neir-specification.ja.md)** / **[Semantics & Bidirectionality Taxonomy (Japanese)](docs/semantics-and-bidirectionality-taxonomy.ja.md)** / **[Colab GPU Bridge (Japanese)](docs/colab-gpu-training-bridge.ja.md)**
- **[Technical Guide, Phases 1–5c (Japanese)](docs/guide/README.ja.md)** / [Research Questions (Issue #1)](https://github.com/Cerune-Lang/Nerune/issues/1)

---

## Citation & License

- Citation: [CITATION.cff](CITATION.cff) / [References](REFERENCES.md) / [Acknowledgments & AI Disclosure](ACKNOWLEDGMENTS.md) / [Contributing](CONTRIBUTING.md)
- License: Dual-licensed under [MIT License](LICENSE-MIT) or [Apache License 2.0](LICENSE-APACHE) (`MIT OR Apache-2.0`) — [LICENSE](LICENSE) / [NOTICE](NOTICE)
