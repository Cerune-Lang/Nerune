# Nerune

日本語 | [English](README.en.md)

Nerune は、[Cerune](https://github.com/Cerune-Lang/Cerune) 向けの実験的な機械学習ライブラリ兼、研究概念 **Model Semantic IR** を具体化した独立中間表現 **Nerune IR（NEIR / `.neir`）** による双方向コンパイラ・形式検証プロジェクトです。

次の 3 つの柱で構成されています。

1. **Nerune Library**: Cerune 上の機械学習ライブラリ（Tensor、層、汎用 Tape AD、損失、Optimizer、学習）
2. **Nerune Compiler & Nerune IR（NEIR / `.neir`）**: 独立して読込・検証・実行・差分計算・部分コンパイルできる中間表現 `.neir` と、`Cerune Source / HIR ⇄ NEIR ⇄ ニューラルネットワーク` の双方向変換処理系
3. **Nerune Verification**: 意味保存・事前凍結 $(E, I, B)$ 編集契約・誤差上界・SHA-256 拘束観測バンドル・Lean 4 (`v4.36.0`) 形式検証基盤

---

## エコシステム上の役割分担

| プロジェクト | 責務 |
| --- | --- |
| [Cerune](https://github.com/Cerune-Lang/Cerune) | 汎用プログラミング言語、フロントエンド、HIR（`.ceir`）/ MIR / SSA / VM、言語側 Lean 検証・観測基盤 |
| [Quantelia](https://github.com/Cerune-Lang/Quantelia) | ML 非依存の汎用数値計算、Tensor、線形代数、初等関数、区間演算、誤差階層 |
| **Nerune** | **Nerune Library**（ML 実装）、**Nerune Compiler & NEIR**（`.neir`・双方向変換・部分コンパイル）、**Nerune Verification**（編集契約・形式検証・実験） |

詳細は [全体アーキテクチャ・責務分離・二系統ロードマップ](docs/architecture-and-roadmap.ja.md) を参照してください。

---

## 現在の構成と到達状況

| 領域 | 主な内容（実装・検証済み） | 場所 |
| --- | --- | --- |
| **Nerune Library**（Cerune） | Tensor、Tensor 単位 AD（`src/autograd/tensor_ad.ceru`）・スカラー Tape AD、`Identity`/`ReLU`/`Softplus`/`SiLU`/`GELU`、`LayerNorm`/`RMSNorm`/`ScaledDotProductAttention`、多層 `MLPModel`・`freeze_mask`、明示状態 PRNG（一様・Box-Muller ガウス）・MSE・Softmax/CE/BCE・SGD/Adam（Cerune 4 実行経路で一致を確認） | `src/`, `examples/`, `vendor/quantelia/` |
| **Nerune IR（NEIR / `.neir`）& スキーマ** | `nerune-neir-v1`（`cpwl_1layer`）および `nerune-neir-v2`（多出力 `cpwl_multi_output`・残差/結合対応多層 `cpwl_deep_dag`・滑らか活性化 `smooth_hybrid`・多次元静的形状＋メモリ予算契約付き `tensor_graph`）、責務別 9 JSON Schema（Draft 2020-12）、Parser / Printer / Verifier / bias-first 独立 Interpreter、13 サブコマンド `nerune-neir` CLI、SHA-256 拘束 15 ファイル観測バンドル & `replay`、レガシー無損失移行 | [NEIR 仕様書](docs/neir-specification.ja.md), [schemas/](schemas/neir.v2.schema.json) |
| **Nerune Compiler**（Rust） | 実 `cerune-lang` HIR ⇄ `.neir` ⇄ 単層・2 層入れ子 `relu`・3 隠れ層 `DeepReLUMLP`・滑らか活性化誤差上界付き `SmoothMLP`、7 失敗分類、Python ゼロ学習→部分コンパイル→Cerune 4 経路再推論（統合テスト 14 本） | [experiments/bidirectional_compiler](experiments/bidirectional_compiler/README.md) |
| **Nerune Verification**（Lean 4.36.0） | ゼロ外部依存 Lean 4 パッケージで **18 全称定理 + 3 機械検証反例**（`sorryAx` / 独自公理ゼロ）、TorchLean / FloatLib 変換境界監査、既存コード批判的監査、Rust⇄Python⇄Lean 相互運用検証 | [experiments/formal_verification](experiments/formal_verification/README.md), [TorchLean 設計メモ](docs/torchlean-formal-verification.ja.md) |
| **Model Semantic IR 研究**（Python） | Phase 1〜5c（1〜4 層 MLP・対照実験・批判的監査）、Python 独立 NEIR 検証器・自動回帰テスト（32 本）、技術ガイド 10 本 | [experiments/model_semantic_ir](experiments/model_semantic_ir/README.md), [docs/guide](docs/guide/README.ja.md) |

### 明示的な未実装・未証明の範囲

- **未実装**: `tensor_graph`（Attention / LayerNorm / Conv / 確率ノードを含む VAE・GAN・Diffusion・Transformer 向け `.neir` 拡張）、3 層以上の入れ子 HIR→NN lowering、Tensor 単位の高次元 Tape AD、実世界データセットへの適用（未対応の `ir_kind` やスキーマは暗黙近似せず拒否します）。
- **未解決の証明義務**: Cerune 実 HIR/Source 意味論↔NEIR（`OPEN-1`）、Mathlib 超越関数・導関数証明（`OPEN-2`）、`FloatLib Binary 11 52` による `f64` 丸め誤差証明（`OPEN-3`）、Cerune 4 経路 `f64` 普遍等価性（`OPEN-4`）、多層 $L \ge 2$ 逆抽出標準形（`OPEN-5`）、Tape AD 勾配計算の形式証明（詳細は [NEIR 仕様書](docs/neir-specification.ja.md) および [既知の制約](docs/guide/09-limitations-and-open-questions.ja.md)）。

現在の API や内部表現は研究段階であり、Cerune・Quantelia の発展とあわせて変更される可能性があります。

---

## 試す

目的に応じてリポジトリのルートから実行できます。

```sh
# 1. Nerune Library（Cerune 実行環境が必要）
cerune run examples/basic_tensor.ceru
cerune run examples/mlp_train.ceru
cerune run examples/tape_and_classification.ceru

# 2. Nerune Compiler & NEIR CLI（Rust 1.98.0 が必要）
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- \
  replay experiments/bidirectional_compiler/observations_neir_v1/S1_roundtrip_direct_patch

# 3. Nerune Verification（Lean 4.36.0 が必要）
(cd experiments/formal_verification && lake build)
python experiments/formal_verification/run_audit.py

# 4. Model Semantic IR Python 実験・相互運用テスト（numpy / scipy が必要）
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
```

開発中の Cerune を使う場合は、環境に合わせて `cerune` を `cargo run --quiet --` などへ置き換えてください。

---

## ドキュメント入口

- **設計・仕様**
  - [全体アーキテクチャ・責務分離・二系統ロードマップ](docs/architecture-and-roadmap.ja.md)
  - [Nerune IR（NEIR / `.neir`）仕様書・JSON 形式統合整理・観測バンドル設計](docs/neir-specification.ja.md)
  - [Cerune 汎用 Compute Target（GPU）設計メモ](docs/cerune-gpu-compute-target-design.ja.md)
  - [設計メモ一覧（`docs/`）](docs/README.md) / [研究上の問い（Issue #1）](https://github.com/Cerune-Lang/Nerune/issues/1)
- **形式検証・監査**
  - [TorchLean 連携調査・変換境界監査・形式検証設計](docs/torchlean-formal-verification.ja.md)
  - [独立 Lean 4 形式検証実験 README](experiments/formal_verification/README.md)
- **研究ガイド・実験**
  - [Model Semantic IR 人間向け技術ガイド（Phase 1〜5c）](docs/guide/README.ja.md)
  - [最小双方向コンパイラ実験ハーネス README](experiments/bidirectional_compiler/README.md)
  - [Phase 1〜5c Python 実験・観測結果](experiments/model_semantic_ir/README.md)

---

## 引用

研究で Nerune・NEIR または Model Semantic IR の実験成果物を利用する場合は、[CITATION.cff](CITATION.cff) を参照してください。再現性のため、使用した Git コミット SHA またはリリース版を併記してください（現時点では研究ソフトウェアの引用情報であり、査読済み論文や DOI を意味するものではありません）。

[参考文献・関連研究](REFERENCES.md) / [謝辞・AI 利用の開示](ACKNOWLEDGMENTS.md) / [貢献方法](CONTRIBUTING.md)

## License

Nerune は [MIT License](LICENSE-MIT) または [Apache License 2.0](LICENSE-APACHE) のデュアルライセンス（`MIT OR Apache-2.0`）で公開しています。利用者はどちらか一方を選択できます。

[ライセンス概要](LICENSE) / [NOTICE](NOTICE)

既に付与された利用許諾は引き続き有効です。外部依存関係には各自のライセンスが適用されます。
