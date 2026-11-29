# Nerune

日本語 | [English](README.en.md)

Neruneは、[Cerune](https://github.com/Hokutaka/Cerune)向けの実験的な機械学習ライブラリです。

Tensor計算、線形代数、ニューラルネットワーク、学習処理などを少しずつ実装していきます。

まだかなり初期段階です。まずは小さなTensor実装と基本的な数値計算から始めます。

## 今やりたいこと

- Tensor
- 基本的な数値演算
- 行列演算
- ニューラルネットワーク
- Autograd
- Optimizer

現在のAPIや内部表現は仮のもので、Cerune側の機能と一緒に変わる可能性があります。

## 試す

Ceruneを用意した上で、リポジトリのルートから実行します。

```sh
cerune run examples/basic_tensor.ceru
cerune run examples/model_semantic_ir_v2.ceru
```

開発中のCeruneを使う場合は、環境に合わせて `cerune` を `cargo run --quiet --` などへ置き換えてください。

## 文書

設計メモは [docs](docs/README.md) に置きます。

## License

MIT License
