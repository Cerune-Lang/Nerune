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

## Model Semantic IR の研究

学習済みモデルの計算構造を抽出し、人間と AI が理解・編集・検証できる中間表現を研究しています。現時点の対象は主に小規模な MLP と人工ベンチマークであり、一般の深層モデルへの適用は未検証です。

- [人間向け技術ガイド（数学・IR 編集・API）](docs/guide/README.ja.md)
- [実験コード・観測結果](experiments/model_semantic_ir/README.md)
- [研究上の問い（Issue #1）](https://github.com/Cerune-Lang/Nerune/issues/1)

## 引用

研究で Nerune または Model Semantic IR の実験成果物を利用する場合は、[CITATION.cff](CITATION.cff) を参照してください。GitHub の「Cite this repository」から引用形式を取得できます。

再現性のため、引用には使用した Git コミット SHA またはリリースのバージョンを併記してください。現時点では研究ソフトウェアとしての引用情報を提供しており、査読済み論文や DOI を意味するものではありません。将来的な DOI 取得については、リリースのアーカイブとあわせて検討します。

[参考文献・関連研究](REFERENCES.md) / [謝辞・AI 利用の開示](ACKNOWLEDGMENTS.md) / [貢献方法](CONTRIBUTING.md)

## License

[Apache License 2.0](LICENSE)（[NOTICE](NOTICE)）。

ライセンス変更前の公開版（例: [変更直前の MIT 版](https://github.com/Cerune-Lang/Nerune/tree/65c936c562a257945aafd99f0c883dfeeb7550f0)）について、既に付与された MIT License の利用許諾は引き続き有効です。外部依存関係には各自のライセンスが適用されます。
