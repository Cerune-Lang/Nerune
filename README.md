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

### ファイルから全結合層の重みを読み込む

[2 入力・2 出力の例](examples/dense_weights.ceru)は、[dense.txt](examples/weights/dense.txt) の各行を「入力 1 の重み、入力 2 の重み、バイアス」の順に読み取ります。入力 `[2, 1]` に対し、1 行目は `1.5 × 2 − 0.5 × 1 + 0.25 = 2.75`、2 行目は `−0.875` を返します。

```sh
cerune run examples/dense_weights.ceru --file-root examples/weights
```

この例は `std:fs` で指定フォルダの UTF-8 テキストを最大 4,096 バイト読みます。小さな層を NumPy から渡す場合は、重み行列 `W` の右端にバイアス列 `b` を加えて `np.savetxt("dense.txt", np.column_stack((W, b)))` で保存できます。

[重みの読込み](src/nn/dense_text.ceru)に使う `parse(text, in_dim, out_dim, activation)` は、空白またはタブで区切った数値を受け取ります。改行は LF と CRLF に対応し、最終行の改行は省略できます。

| 検査順 | `DenseRead` の結果 |
| --- | --- |
| 1. 入出力の次元がともに正か | 0 以下なら `InvalidDimensions` |
| 2. 全行の列数と行数が合うか | 空行を含む列数の誤りは `ColumnCount`、行数の誤りは `RowCount` |
| 3. 各数値を `std:num::float` で `f64` に変換できるか | 書式の誤りは `InvalidNumber`、範囲の超過は `OutOfRange`。行と列は 1 から数える |
| 4. 読込み完了 | `Loaded` の `layer` を `dense::dense_forward` に渡す |

[登録したアプリ](Cerune.toml)の[実行時の許可](Cerune.permissions.toml)は `dense.txt` の読取りだけです。`cerune project plan dense-weights --manifest Cerune.toml` で確認できます。

保存形式 IR 53・VM 47 に対応した Cerune 開発版と Python 3.11 以降がある場合は、`python scripts/verify_ci.py --cerune-images cerune` で両形式を一度ずつ作れます。重みを変えた2例と数値・列・範囲の誤り3例を、HIR・MIR・SSA・VMと保存した2形式で実行します。

[異常系の実行例](examples/dense_text_checks.ceru)では、巨大な次元の積を計算する前にデータ件数を検査することも確かめています。

### 小さな数値でも結果を確かめる

[Adam の学習例](examples/mlp_train.ceru)では、勾配が `1e-12` のときに最初の更新量が約 `−4.9995e-6` になることを確かめます。[ReLU の例](examples/model_semantic_ir_v2.ceru)では、入力に掛ける重みを 2⁻⁴⁰ 倍、出力側の重みを 2⁴⁰ 倍にして、出力と抽出した平面がともに元のモデルと一致するかを調べます。

```sh
cerune run examples/mlp_train.ceru
cerune run examples/model_semantic_ir_v2.ceru
```

### BPE の結合順とトークンの位置を確認する

[結合規則の例](examples/bpe_priority.ceru)は `A日A日` を UTF-8 のバイトからトークンに変換します。各バイトの ID はバイト値に 4 を足した数です。

```sh
cerune run examples/bpe_priority.ceru
```

[トークナイザー](src/tokenizer.ceru)は規則を表の先頭から調べ、使える規則が見つかると、その組を左から重なりなく結合します。次の規則は改めて表の先頭から探します。最初の探索では、8 バイトから作れる隣接 7 組のうち 2 組目で先頭の規則が使えます。どの規則も使えない場合はすべての組を調べます。

この例では「日」の先頭 2 バイトを結合する規則が、「A」と「日」の先頭バイトを結合する規則より上にあります。次のパスで「日」が 1 個のトークンになり、結果は `[69, 262, 69, 262]` です。

`std:collections::position` に有効な範囲 `encoded.data[0 .. encoded.length]` を貸すと、最初の「日」の位置は `Some{value: 1}` です。続いて復元した `A日A日` と、結合順、`AAA` の先頭 2 文字の結合、使用する規則数を確かめた結果が 3 行の `true` で表示されます。

`encode_bpe_bytes` と `encode_bpe_string` は、`merge_left`、`merge_right`、`merge_id` の各列の先頭から `num_merges` 行を使います。規則数が負の場合や、1 列でも指定した行数に足りない場合は、探索前に `ok` が `false`、`length` が `0` の `SeqResult` を返します。`NERUNE_BPE_TABLE_LENGTHS:` に続く 4 行の `true` は、負の規則数と各列の不足を順に検出できたことを示します。

### 研究用ツール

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
