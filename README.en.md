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

## License

MIT License
