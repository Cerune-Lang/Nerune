# Nerune

[日本語](README.md) | English

Nerune is an experimental machine learning library for [Cerune](https://github.com/Hokutaka/Cerune).

The project will gradually grow support for tensor computation, linear algebra, neural networks, training, and related tools.

It is still at a very early stage. The first step is a small tensor implementation and basic numerical operations.

## Planned

- Tensors
- Basic numerical operations
- Matrix operations
- Neural networks
- Autograd
- Optimizers

The current API and internal representation are provisional and may change together with Cerune.

## Try it

With Cerune available, run from the repository root:

```sh
cerune run examples/basic_tensor.ceru
cerune run examples/model_semantic_ir_v2.ceru
```

When using a development build of Cerune, replace `cerune` with the command appropriate for your environment, such as `cargo run --quiet --`.

## Documentation

Design notes live under [docs](docs/README.md).

## Model Semantic IR research

The project investigates intermediate representations that allow humans and AI to inspect, edit, and verify the computational structure of trained models. Current evidence primarily concerns small MLPs and synthetic benchmarks; applicability to neural networks in general remains unverified.

- [Human-oriented technical guide (Japanese)](docs/guide/README.ja.md)
- [Experiment code and observations](experiments/model_semantic_ir/README.md)
- [Research questions (Issue #1)](https://github.com/Cerune-Lang/Nerune/issues/1)

## Citation

If you use Nerune or its Model Semantic IR research artifacts, see [CITATION.cff](CITATION.cff). GitHub's "Cite this repository" provides citation formats.

For reproducibility, include the exact Git commit SHA or release version used. This is a research software citation, not a claim of a peer-reviewed publication or an assigned DOI. A release archive and DOI may be considered in the future.

[References and related work](REFERENCES.md) / [Acknowledgments and AI disclosure](ACKNOWLEDGMENTS.md) / [Contributing](CONTRIBUTING.md)

## License

Nerune is dual-licensed under either the [MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE), at your option (`MIT OR Apache-2.0`). You may choose either license; you do not need to comply with both.

[License overview](LICENSE) / [NOTICE](NOTICE)

Previously granted license permissions remain in effect. External dependencies remain subject to their own licenses.
