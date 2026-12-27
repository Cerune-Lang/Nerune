# Nerune

日本語 | [English](README.en.md)

Nerune（ネルネ）は、[Cerune（セルーン）](https://github.com/Cerune-Lang/Cerune) 向けの実験的な機械学習ライブラリおよび、学習済みニューラルネットワークの内部構造解析・非破壊な機能追加・プログラムとの双方向変換を検証するリポジトリです。

研究範囲・実測結果・反例・先行研究との差分は [docs/research-overview.ja.md](docs/research-overview.ja.md) を参照してください。

## 構成

| 目的 | ツール | 場所 |
| --- | --- | --- |
| GUI で中間表現・回路・対話時の内部状態を見る | Nerune Studio（Rust GUI；89M 推論は Python ワーカー連携） | [`tools/nerune_studio/`](tools/nerune_studio/README.md) |
| モデルの監査・非破壊追加・ローカル対話を行う | バンドル CLI・監査スクリプト（Python + NumPy） | [`experiments/model_semantic_ir/`](experiments/model_semantic_ir/README.md) |
| Colab GPU でモデルを学習する | 学習ノートブック（PyTorch） | [`colab/nerune_colab_train.ipynb`](colab/nerune_colab_train.ipynb) |
| プログラム ⇄ 中間表現 ⇄ NN を変換・監査する | 双方向コンパイラ & CLI（Rust） | [`experiments/bidirectional_compiler/`](experiments/bidirectional_compiler/README.md) |
| Cerune 言語上で ML モデルを実行する | Nerune ライブラリ（Cerune） | `src/`, `examples/` |
| 構造条件と反例を機械確認する | Lean 4 検証パッケージ | [`experiments/formal_verification/`](experiments/formal_verification/README.md) |

## クイックスタート

[Cerune v0.12.0](https://github.com/Cerune-Lang/Cerune/releases/tag/v0.12.0) で [2 行 2 列のテンソル](examples/basic_tensor.ceru)を作り、[次元とデータ件数を照合する例](examples/tensor_shape.ceru)を試せます。外部から受け取った値は `tensor::validate` に渡します。成功すると要素数が分かり、失敗すると負の次元、積の桁あふれ、件数の不一致を調べられます。`tensor::numel` は次元を確認した後に使います。

```sh
cerune run examples/basic_tensor.ceru
cerune run examples/tensor_shape.ceru
```

Studio の起動と研究用のテストには次のコマンドを使います。

```sh
# Nerune Studio（GUI）
cargo run --release --manifest-path tools/nerune_studio/Cargo.toml

# テスト実行
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
(cd experiments/formal_verification && lake build)
```

公開モデルバンドル（`models-v0.1.0`）は [GitHub Releases](https://github.com/Cerune-Lang/Nerune/releases/tag/models-v0.1.0) に配置しています。

## ドキュメント・関連リンク

- ドキュメント索引: [docs/README.md](docs/README.md)
- 技術記事（双方向コンパイラ検証・連続領域差分検証 SISM・Paletta 6 経路・Lean 4）: [docs/articles/model-semantic-ir-bidirectional-verification.ja.md](docs/articles/model-semantic-ir-bidirectional-verification.ja.md)（[English](docs/articles/model-semantic-ir-bidirectional-verification.en.md)）
- 研究範囲・結果・反例の整理: [docs/research-overview.ja.md](docs/research-overview.ja.md)
- Paletta 6 経路暗号検証サンプル: [examples/paletta/README.md](examples/paletta/README.md)
- エコシステム: [Cerune](https://github.com/Cerune-Lang/Cerune) / [Quantelia](https://github.com/Cerune-Lang/Quantelia) / Nerune
- 引用・ライセンス: [CITATION.cff](CITATION.cff) / [REFERENCES.md](REFERENCES.md) / [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) / `MIT OR Apache-2.0`（[LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE), [NOTICE](NOTICE)）
