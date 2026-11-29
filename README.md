# Nerune

日本語 | [English](README.en.md)

Nerune は、[Cerune](https://github.com/Cerune-Lang/Cerune) 向けの実験的な機械学習ライブラリ兼、**Model Semantic IR** を用いた双方向コンパイラ研究プロジェクトです。

まだ初期段階ですが、次の 2 つの柱を並行して進めています（通常の機械学習ライブラリとしての責務を維持しつつ、共通モデル表現を介して双方向コンパイラ研究と接続する設計です）。

1. **Nerune Library（機械学習ライブラリ）**: Tensor 計算、ニューラルネットワーク、Autograd、Optimizer、学習処理の実装
2. **Model Semantic IR & Bidirectional Compiler（研究・試作）**: 学習済みモデルと人間・AI の双方が理解・編集・検証できる中間表現、および `Cerune HIR ⇄ Model Semantic IR ⇄ ニューラルネットワーク` の双方向変換実験

---

## エコシステム上の位置づけ

Nerune は Cerune エコシステム内で以下の役割分担を前提としています（詳細は [全体アーキテクチャ・責務分離・二系統ロードマップ](docs/architecture-and-roadmap.ja.md) を参照）。

| プロジェクト | 役割 |
| --- | --- |
| [Cerune](https://github.com/Cerune-Lang/Cerune) | 汎用プログラミング言語、フロントエンド、HIR/MIR、実行系、観測基盤 |
| [Quantelia](https://github.com/Cerune-Lang/Quantelia) | 機械学習に依存しない汎用数値計算、Tensor、線形代数、区間演算、誤差階層 |
| **Nerune** | 機械学習ライブラリ（モデル定義・学習）および Model Semantic IR・双方向コンパイラ・検証・実験 |

---

## 現在の状況と構成

| 領域 | 現状 | 主な場所 |
| --- | --- | --- |
| **Cerune 実装（Library / IR v2）** | Tensor、`src/autograd/tape.ceru`（汎用計算グラフ Tape AD）、`src/nn/`（`Identity`/`ReLU`/`Softplus`/`SiLU`/`GELU`・`DenseLayer`・`freeze_mask`・多層 `MLPModel`・明示的逆伝播）、`src/train/`（明示状態 PRNG・MSE・Softmax/CE/BCE・SGD/Adam）、Model Semantic IR v2 を実装済み（Cerune 4 実行経路で一致を確認） | `src/`, `examples/`, `vendor/quantelia/` |
| **Model Semantic IR 研究（Phase 1〜5c）** | 1〜4 層 MLP（ReLU / Softplus / GELU / SiLU）と人工ベンチマークでの検証、批判的監査・対照実験、29 件の自動回帰テスト、人間向け技術ガイド 10 本を整備済み | [experiments/model_semantic_ir](experiments/model_semantic_ir/README.md), [docs/guide](docs/guide/README.ja.md) |
| **最小双方向コンパイラ・Nerune IR（NEIR / `.neir`）** | 実 `cerune-lang` HIR（`ir::Program`）⇄ 独立 `.neir`（`nerune-neir-v1` Parser/Printer/Verifier/Interpreter・12 サブコマンド `nerune-neir` CLI・8 本の JSON Schema）⇄ 単層・2 層入れ子 `relu`・3 隠れ層 `DeepReLUMLP`・滑らか活性化誤差上界付き `SmoothMLP`、SHA-256 拘束 15 ファイル観測バンドル＆`replay` 検証、Python ゼロ学習→部分コンパイル→Cerune 4 経路再推論（統合テスト 14 本） | [experiments/bidirectional_compiler](experiments/bidirectional_compiler/README.md), [NEIR 仕様書](docs/neir-specification.ja.md), [schemas/](schemas/neir.v1.schema.json) |
| **Lean 4 形式検証実験（TorchLean 調査・監査）** | Lean 4.36.0 ゼロ依存パッケージで 18 定理・3 機械検証済み反例（`sorryAx` / 独自公理ゼロ）を検証済み。TorchLean / FloatLib の変換境界調査、既存コードの批判的監査（バグ 2 件修正・IEEE-754 `f64` 反例実証）、未解決証明義務 5 件を観測バンドルに記録 | [experiments/formal_verification](experiments/formal_verification/README.md), [設計メモ](docs/torchlean-formal-verification.ja.md) |
| **未実装・未検証の範囲** | 3 層以上の入れ子 HIR→NN lowering、多出力 HIR lowering、Tensor 単位の高次元 Tape AD、Mathlib 超越関数/`FloatLib Binary 11 52` 証明書、一般の深層アーキテクチャ（Attention/Normalization）や実世界データへの適用は今後の課題 | [既知の制約・未解決課題](docs/guide/09-limitations-and-open-questions.ja.md) |

現在の API や内部表現は仮のものであり、Cerune や Quantelia の発展とあわせて変更される可能性があります。

---

## 試す

目的に応じて、リポジトリのルートから各構成要素を実行できます。

```sh
# 1. Cerune 上での基本 Tensor・MLP 推論・ネイティブ Adam 学習・IR v2 例（Cerune 実行環境が必要）
cerune run examples/basic_tensor.ceru
cerune run examples/mlp_inference.ceru
cerune run examples/mlp_train.ceru
cerune run examples/deep_and_smooth_mlp.ceru
cerune run examples/tape_and_classification.ceru
cerune run examples/model_semantic_ir_v2.ceru

# 2. 最小双方向コンパイラ実験ハーネス & Nerune IR (NEIR) CLI（Rust 1.98.0 が必要）
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-bidir-exp
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- \
  replay experiments/bidirectional_compiler/observations_neir_v1/S1_roundtrip_direct_patch

# 3. Python 実験回帰テスト・入門チュートリアル（numpy / scipy が必要）
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
python experiments/model_semantic_ir/tutorial_walkthrough.py

# 4. 独立 Lean 4 形式検証実験・公理監査・反例観測バンドル（Lean 4.36.0 が必要）
lake --dir experiments/formal_verification build
python experiments/formal_verification/run_audit.py
```

開発中の Cerune を使う場合は、環境に合わせて `cerune` を `cargo run --quiet --` などへ置き換えてください。

---

## ドキュメント入口

- **[全体アーキテクチャ・責務分離・二系統ロードマップ](docs/architecture-and-roadmap.ja.md)**（プロジェクト全体の設計と Library / Compiler ロードマップ）
- **[Nerune IR（NEIR / `.neir`）仕様書・JSON 形式統合整理・観測バンドル設計](docs/neir-specification.ja.md)**（公式命名、棚卸し、8 本の JSON Schema、`nerune-neir` CLI、SHA-256 拘束証明書）
- **[TorchLean 連携調査・変換境界監査・形式検証設計](docs/torchlean-formal-verification.ja.md)** / **[Lean 4 検証実験 README](experiments/formal_verification/README.md)**（18 定理・3 反例・既存コード監査・5 未解決証明義務）
- **[Model Semantic IR 人間向け技術ガイド（Phase 1〜5c）](docs/guide/README.ja.md)**（再点検記録・数学的背景・IR 仕様・編集チュートリアル・API リファレンス・制約一覧）
- **[最小双方向コンパイラ実験ハーネス README](experiments/bidirectional_compiler/README.md)**（実 Cerune HIR ⇄ IR ⇄ ReLU MLP の仕様・再現手順・全 10 ケース実測・状態区分）
- **[Phase 1〜5c 実験コード・観測結果](experiments/model_semantic_ir/README.md)**
- **[設計メモ一覧（docs）](docs/README.md)** / **[研究上の問い（Issue #1）](https://github.com/Cerune-Lang/Nerune/issues/1)**

---

## 引用

研究で Nerune または Model Semantic IR の実験成果物を利用する場合は、[CITATION.cff](CITATION.cff) を参照してください。GitHub の「Cite this repository」から引用形式を取得できます。

再現性のため、引用には使用した Git コミット SHA またはリリースのバージョンを併記してください。現時点では研究ソフトウェアとしての引用情報を提供しており、査読済み論文や DOI を意味するものではありません。将来的な DOI 取得については、リリースのアーカイブとあわせて検討します。

[参考文献・関連研究](REFERENCES.md) / [謝辞・AI 利用の開示](ACKNOWLEDGMENTS.md) / [貢献方法](CONTRIBUTING.md)

## License

Nerune は [MIT License](LICENSE-MIT) または [Apache License 2.0](LICENSE-APACHE) のデュアルライセンス（`MIT OR Apache-2.0`）で公開しています。利用者はどちらか一方を選択できます。

[ライセンス概要](LICENSE) / [NOTICE](NOTICE)

既に付与された利用許諾は引き続き有効です。外部依存関係には各自のライセンスが適用されます。
