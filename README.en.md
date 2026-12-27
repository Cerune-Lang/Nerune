# Nerune

[日本語](README.md) | English

Nerune is an experimental machine learning library for [Cerune](https://github.com/Cerune-Lang/Cerune) and a research repository for studying internal neural network analysis, non-destructive module linking, and bidirectional conversion between programs and networks.

For research scope, empirical results, counterexamples, and comparisons with prior work, see [docs/research-overview.ja.md](docs/research-overview.ja.md) and [docs/README.md](docs/README.md).

## Layout

| Purpose | Tool | Location |
| --- | --- | --- |
| Desktop IDE for IR, circuits, and chat internals | Nerune Studio (Rust GUI; 89M chat via Python worker) | [`tools/nerune_studio/`](tools/nerune_studio/README.md) |
| Model auditing, non-destructive linking, and CLI chat | Bundle CLI & audit scripts (Python + NumPy) | [`experiments/model_semantic_ir/`](experiments/model_semantic_ir/README.md) |
| Train models on Colab GPUs | Training notebook (PyTorch) | [`colab/nerune_colab_train.ipynb`](colab/nerune_colab_train.ipynb) |
| Convert and audit Source ⇄ IR ⇄ NN | Bidirectional compiler & CLI (Rust) | [`experiments/bidirectional_compiler/`](experiments/bidirectional_compiler/README.md) |
| Run ML models in Cerune | Nerune library (Cerune) | `src/`, `examples/` |
| Machine-check structural contracts & counterexamples | Lean 4 verification package | [`experiments/formal_verification/`](experiments/formal_verification/README.md) |

## Quick Start

Use [Cerune v0.12.0](https://github.com/Cerune-Lang/Cerune/releases/tag/v0.12.0) to [build a 2 × 2 tensor](examples/basic_tensor.ceru) and [check the dimensions against the data length](examples/tensor_shape.ceru). For external input, `tensor::validate` returns the element count or identifies a negative dimension, a product overflow, or a length mismatch. Use `tensor::numel` once the dimensions are known to be valid.

```sh
cerune run examples/basic_tensor.ceru
cerune run examples/tensor_shape.ceru
```

To launch Studio or run the research tests, use the following commands.

```sh
# Launch Nerune Studio (GUI)
cargo run --release --manifest-path tools/nerune_studio/Cargo.toml

# Run tests
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
(cd experiments/formal_verification && lake build)
```

Pretrained model bundles (`models-v0.1.0`) are published on [GitHub Releases](https://github.com/Cerune-Lang/Nerune/releases/tag/models-v0.1.0).

## Documentation & Links

- Documentation index: [docs/README.md](docs/README.md)
- Technical article (bidirectional compiler verification, continuous-domain SISM diff verification, Paletta 6-route & Lean 4): [docs/articles/model-semantic-ir-bidirectional-verification.en.md](docs/articles/model-semantic-ir-bidirectional-verification.en.md) ([日本語](docs/articles/model-semantic-ir-bidirectional-verification.ja.md))
- Research scope, results & counterexamples (Japanese): [docs/research-overview.ja.md](docs/research-overview.ja.md)
- Paletta 6-route cryptographic verification sample: [examples/paletta/README.md](examples/paletta/README.md)
- Ecosystem: [Cerune](https://github.com/Cerune-Lang/Cerune) / [Quantelia](https://github.com/Cerune-Lang/Quantelia) / Nerune
- Citation & license: [CITATION.cff](CITATION.cff) / [REFERENCES.md](REFERENCES.md) / [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) / `MIT OR Apache-2.0` ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE), [NOTICE](NOTICE))
