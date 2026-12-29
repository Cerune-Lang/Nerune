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

### Load a dense layer from a file

The [two-input, two-output example](examples/dense_weights.ceru) reads each row of [dense.txt](examples/weights/dense.txt) as two weights followed by a bias. For the input `[2, 1]`, the first row gives `1.5 × 2 − 0.5 × 1 + 0.25 = 2.75` and the second gives `−0.875`.

```sh
cerune run examples/dense_weights.ceru --file-root examples/weights
```

The example uses `std:fs` to read up to 4,096 bytes of UTF-8 text from the specified directory. To export a small layer from NumPy, append the bias vector `b` to the weight matrix `W` as the last column with `np.savetxt("dense.txt", np.column_stack((W, b)))`.

The [parser](src/nn/dense_text.ceru) accepts `parse(text, in_dim, out_dim, activation)`. Separate numbers with spaces or tabs and rows with LF or CRLF. The final newline is optional.

| Check order | `DenseRead` result |
| --- | --- |
| 1. Both dimensions must be positive | `InvalidDimensions` for zero or negative dimensions |
| 2. Check the width of each row, then the row count | `ColumnCount` for an incorrect width, including a blank line, or `RowCount` for an incorrect height |
| 3. Convert each number to `f64` with `std:num::float` | `InvalidNumber` for syntax errors or `OutOfRange` for overflow. Row and column numbers start at 1 |
| 4. Return the layer | Pass the `layer` field of `Loaded` to `dense::dense_forward` |

The [registered application](Cerune.toml) requests [read access to `dense.txt`](Cerune.permissions.toml) only. Inspect it with `cerune project plan dense-weights --manifest Cerune.toml`.

With Python 3.11+ and a Cerune development build supporting IR 53 and VM 47, run `python scripts/verify_ci.py --cerune-images cerune`. It builds each image once and checks two sets of weights, a malformed number, a missing column and an overflow on HIR, MIR, SSA, VM and both saved images.

The [validation example](examples/dense_text_checks.ceru) also checks that the parser verifies the amount of data before multiplying large dimensions.

### Check small values against a known result

The [Adam example](examples/mlp_train.ceru) checks that a gradient of `1e-12` gives a first update of about `−4.9995e-6`. The [ReLU example](examples/model_semantic_ir_v2.ceru) scales the input weight by 2⁻⁴⁰ and the output weight by 2⁴⁰, then checks that both the prediction and the extracted plane match the original model.

```sh
cerune run examples/mlp_train.ceru
cerune run examples/model_semantic_ir_v2.ceru
```

### Check BPE merge priority and token positions

The [merge example](examples/bpe_priority.ceru) converts the UTF-8 bytes of `A日A日` into tokens. Each byte starts with an ID equal to the byte value plus 4.

```sh
cerune run examples/bpe_priority.ceru
```

The [tokenizer](src/tokenizer.ceru) takes the first applicable rule in table order, merges all non-overlapping occurrences from left to right, then restarts at the top of the table. On the first pass, the first rule matches the second of seven adjacent pairs. A pass with no match still checks every pair for every rule.

Here the rule joining the first two bytes of 日 takes priority over the rule joining A with the first byte of 日. The next pass completes each 日, producing `[69, 262, 69, 262]`.

`std:collections::position` borrows the populated range `encoded.data[0 .. encoded.length]` and reports `Some{value: 1}` for the first 日. The example then prints the decoded `A日A日` and three `true` lines for merge priority, the first two letters merging in `AAA`, and the number of active rules.

`encode_bpe_bytes` and `encode_bpe_string` use the first `num_merges` rows of `merge_left`, `merge_right`, and `merge_id`. If the count is negative or any column has fewer rows, the encoder returns a `SeqResult` with `ok` set to `false` and `length` set to `0` before searching. The four `true` lines after `NERUNE_BPE_TABLE_LENGTHS:` confirm detection of a negative count and a short column in each of the three positions.

### Research tools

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
