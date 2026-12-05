# Nerune

日本語 | [English](README.en.md)

Nerune（ネルネ）は、[Cerune（セルーン）](https://github.com/Cerune-Lang/Cerune) 向けの実験的な機械学習ライブラリ兼、研究概念 **Model Semantic IR** に基づく **Bidirectional Neural High-Level Synthesis（双方向ニューラル高位合成 / Neural HLS）**・独立中間表現 **Nerune IR（NEIR / `.neir`）**・形式検証フレームワークです。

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

## 目的別ソフトウェア・ツール一覧（どれを使えばいいか）

本リポジトリには用途の異なる複数のアプリ・CLI・検証基盤が含まれています。目的に合わせて以下から選んでください。

### 1. GUI で可視化・IDE 編集・ライブ X-Ray 対話したい
| ソフトウェア | 技術・環境 | できること | 入口・場所 |
| --- | --- | --- | --- |
| **Nerune Studio** | Pure Rust (`egui`/`eframe`)・Win/Mac/Linux ネイティブ | **4 機能統合デスクトップ IDE**：① Source ⇄ 3-Tier IR（S2 `.arir` / S1 `.ciir` / S0 `.opir`）⇄ 2D 幾何・重みヒートマップ・DAG ライブ編集、② T67 Neural Linker 衝突検証、③ 89M NABI 12 層回路マップ＋Rust SHA-256 監査、④ チャット & Live X-Ray（Dark/Light・UI スケール切替対応） | [tools/nerune_studio/](tools/nerune_studio/README.md) |
| **Nerune NABI Web Chat & X-Ray UI** | Python 標準 HTTP サーバ + ブラウザ | ブラウザからローカル 89M バンドルと対話し、NABI Latch（BOS / SET / RESET 注意重み）や発火スキルをリアルタイム診断（`nerune_bundle_cli.py serve-ui` で起動） | [`experiments/model_semantic_ir/nerune_chat_ui.py`](experiments/model_semantic_ir/nerune_chat_ui.py) |

### 2. 学習済みモデル（89M 等）を解剖・監査・スキルリンク・チャットしたい（CLI）
| ソフトウェア | 技術・環境 | できること | 入口・場所 |
| --- | --- | --- | --- |
| **Nerune Bundle CLI** | Python + NumPy（PyTorch 不要） | 89M 等の `nerune-tiny-chat-bundle-v1` に対する統合 CLI：`inspect`（SHA-256 / KV-Cache パリティ）、`audit`（CE12 暗記監査）、`scan-heads`、`comm-map`、`link-skill` / `link-phrase` / `link-pipeline` / `link-manifest` / `unlink-*`、`verify-skills`、`chat`、`serve-ui` | [`experiments/model_semantic_ir/nerune_bundle_cli.py`](experiments/model_semantic_ir/nerune_bundle_cli.py) |
| **NABI Communication Map 解析器** | Python + NumPy | 入力データを使わず重み行列のみから全ヘッド対 Q/K/V 結合・RW-PCA（使用中レジスタ）・$G_{\text{NABI}}$ 空きレジスタ空間抽出・因果アブレーションを実行 | [`experiments/model_semantic_ir/nabi_comm_map.py`](experiments/model_semantic_ir/nabi_comm_map.py) |
| **非リンク入力ストレス監査ツール** | Python + NumPy | Hard Negatives・一般文・長文の全デコードステップにわたるデッドレーン誤発火ゼロ＆PPL 劣化監査を実行 | [`experiments/model_semantic_ir/audit_unlinked_stress.py`](experiments/model_semantic_ir/audit_unlinked_stress.py) |

### 3. GPU（Google Colab）でモデルを事前学習・マルチターン対話 SFT したい
| ソフトウェア | 技術・環境 | できること | 入口・場所 |
| --- | --- | --- | --- |
| **Colab GPU 学習ブリッジ** | PyTorch（Google Colab T4 / L4 / A100） | 日本語 Causal LM のゼロ学習（Stage 1/2）および既存 `.zip` からの Prefix-Sliced マルチターン SFT 追加学習（Stage 2.5）を実行し、ローカル互換 `nerune-tiny-chat-bundle-v1` `.zip` を出力 | [`colab/nerune_colab_train.ipynb`](colab/nerune_colab_train.ipynb) / [`colab/nerune_colab_train.py`](colab/nerune_colab_train.py) |

### 4. Source ⇄ 3-Tier IR ⇄ NN をコンパイル・リンク・独立監査したい（Rust CLI）
| ソフトウェア | 技術・環境 | できること | 入口・場所 |
| --- | --- | --- | --- |
| **Nerune Compiler & `nerune-neir` CLI** | Rust 1.98.0（21 サブコマンド） | Cerune（セルーン）実 HIR ⇄ `.arir` / `.ciir` / `.opir` / `.neir` ⇄ NN の双方向変換、`verify-tiers`、T67 Neural Linker（`link`）、Pure Rust での 89M バンドル SHA-256 独立監査（`inspect-chat-bundle`）、観測バンドル再生（`replay`） | [experiments/bidirectional_compiler/](experiments/bidirectional_compiler/README.md) |

### 5. Cerune 言語上で ML・NABI 回路を実行／検証したい
| ソフトウェア | 技術・環境 | できること | 入口・場所 |
| --- | --- | --- | --- |
| **Nerune Library（Cerune）& CI 検証** | Cerune 4 実行経路（IR/MIR/SSA/VM） | Tensor / Autograd / Transformer / NABI Latch（`src/nn/nabi_latch.ceru`）を Cerune 上で実行し、16 例題の 4 経路バイト一致を自動検証 | `src/` / `examples/` / [`scripts/verify_ci.py`](scripts/verify_ci.py) |

### 6. 定理・反例の形式証明／Phase 1〜11 の個別理論実験を再現したい
| ソフトウェア | 技術・環境 | できること | 入口・場所 |
| --- | --- | --- | --- |
| **Nerune Formal Verification** | Lean 4.36.0（ゼロ外部依存） | 76 普遍定理（T1〜T72）+ 12 機械検証反例（CE1〜CE12）= 88 宣言のカーネル検証・公理監査・IEEE-754 `f64` 数値反例実行 | [experiments/formal_verification/](experiments/formal_verification/README.md) |
| **Model Semantic IR 実験スイート** | Python + NumPy / SciPy | Phase 1〜11h の各個別実験（`run_phase*.py`：DAS 因果抽象・滑らか活性化・VAE/GAN/Diffusion・異 Tokenizer SEC 等）と 88 本の自動回帰テスト | [experiments/model_semantic_ir/](experiments/model_semantic_ir/README.md) |

---

## 現在の構成と到達状況

| 領域 | 主な内容（実装・検証済み） | 場所 |
| --- | --- | --- |
| **Nerune Library**（Cerune） | Tensor、Tensor 単位 AD（`src/autograd/tensor_ad.ceru`）・スカラー Tape AD、`Identity`/`ReLU`/`Softplus`/`SiLU`/`GELU`、`LayerNorm`/`RMSNorm`/`ScaledDotProductAttention`/`CausalScaledDotProductAttention`、Pre-Norm Transformer Block・VAE・GAN・Diffusion（DDPM/DDIM）・多層 Causal LM、**可変 `n_heads` / `d_ff` BOS-Sink Latch / SR-Latch / BOS-Clock（`src/nn/nabi_latch.ceru`）**、`std:string` ネイティブ UTF-8 Byte/BPE Tokenizer（`src/tokenizer.ceru`）＋KV-Cache 付き `string -> string` 自己回帰生成（`src/nn/tiny_chat_lm.ceru`）、明示状態 PRNG（Park-Miller + Box-Muller）・MSE・Softmax/CE/BCE・SGD/Adam（**Cerune 4 実行経路で 16 例題すべてバイト完全一致**） | `src/`, `examples/`, `vendor/quantelia/` |
| **Nerune IR（NEIR / `.neir`）& スキーマ** | `nerune-neir-v1`（`cpwl_1layer`）および `nerune-neir-v2`（`cpwl_multi_output`・`cpwl_deep_dag`・`smooth_hybrid`・多次元静的形状＋`memory_budget_bytes` 契約付き `tensor_graph`）、**3 階層専用テキスト IR（S2 `.arir` / S1 `.ciir` / S0 `.opir`：[examples/ir/](examples/ir/README.md)）**、Tokenizer 形式 `nerune-tok-v1` & NABI/ANI チャットバンドル `nerune-tiny-chat-bundle-v1` / `nerune-skill-manifest-v1`、責務別 11 JSON Schema（Draft 2020-12）、Parser / Printer / Verifier / bias-first 独立 Interpreter、21 サブコマンド `nerune-neir` CLI（`emit-arir` / `emit-ciir` / `emit-opir` / `inspect-ir` / `verify-tiers` / `link` / `inspect-chat-bundle` 含む）、SHA-256 拘束観測バンドル & `replay`、Transformer / VAE / GAN / Diffusion / 多層 Causal LM / Tokenizer / NABI Latch の **Cerune ⇄ Rust ⇄ Python 3 言語パリティ（`<= 1e-12` / SHA-256 完全一致）** | [NEIR 仕様書](docs/neir-specification.ja.md), [schemas/](schemas/neir.v2.schema.json) |
| **Nerune Compiler**（Rust） | 実 `cerune-lang` HIR ⇄ `.arir` / `.ciir` / `.opir` / `.neir` ⇄ 単層・2 層入れ子 `relu`・3 隠れ層 `DeepReLUMLP`・滑らか活性化誤差上界付き `SmoothMLP`・NEIR v2 `tensor_graph`、**Semantic Allocator & Neural Linker**（`src/neural_linker.rs`・`src/neural_linker_experiments.rs`：独立 Cerune モジュール結合・直交基底再配置・解析的 $\ell_1$-Farkas / 球面 Cauchy-Schwarz 衝突検出・層間 `Export/Import` 直列リンク・動的解放/コンパクション）、**NABI バンドル独立監査器（`src/nabi_bundle.rs`：`inspect-chat-bundle`）**、`nerune-tok-v1` Byte/BPE Tokenizer（Python と SHA-256 完全一致・多言語 PBT/Fuzzing）、7 失敗分類、Issue #2 ランダム PBT/Fuzzing、資源コスト推定、Python ゼロ学習→部分コンパイル→Cerune 4 経路再推論（**統合テスト 50 本**：`bidirectional_tests` 8 + `neir_tests` 7 + `neir_v2_tests` 11 + `property_fuzz_tests` 6 + `tokenizer_tests` 3 + `neural_linker_tests` 7 + `neural_linker_frontiers_tests` 4 + `nerune_ir_3tier_tests` 2 + `nabi_bundle_tests` 2） | [experiments/bidirectional_compiler](experiments/bidirectional_compiler/README.md) |
| **Nerune Verification**（Lean 4.36.0） | ゼロ外部依存 Lean 4 パッケージで **76 普遍定理（T1〜T72）+ 12 機械検証反例（CE1〜CE12）= 88/88 宣言 clean**（`sorryAx` / 独自公理ゼロ）、Neural HLS 統合健全性（T47–T49）・Tokenizer 可逆性/BPE 停止性（T50–T53）・KV-Cache/停止契約（T54–T55）・自然言語因果抽出/部分再合成/異 Tokenizer SEC/End-to-End 統合（T56–T63）・**Neural Linker / Semantic Allocation / 解析的 $\ell_1$-Farkas・球面 Cauchy-Schwarz・層間直列リンク・NABI 持続バスラッチ / マルチターン SR-Latch / BOS-Clock Recency SR-Latch（T64–T72）**、TorchLean / FloatLib 変換境界監査、Rust⇄Python⇄Lean 相互運用検証 | [experiments/formal_verification](experiments/formal_verification/README.md), [TorchLean 設計メモ](docs/torchlean-formal-verification.ja.md) |
| **Model Semantic IR / Neural HLS 研究**（Python） | **Phase 1〜11h 全フェーズ完了 + Google Colab GPU 学習ブリッジ**（MLP・滑らか活性化・Transformer/VAE/GAN/Diffusion・学習済み多層 Causal LM・因果抽象/DAS・Neural HLS 順合成/逆合成 SEC/部分再合成/回転基底移植・UTF-8 Byte/BPE Tokenizer・永続 KV-Cache Tiny Chat・実テキスト因果抽出・4 層保存部分再合成・異 Tokenizer SEC・1.3M モデル解剖・自然言語 End-to-End 統合パイプライン・PyTorch GPU 学習→ローカル Nerune 監査/対話 CLI）、Python 独立 NEIR 検証器・自動回帰テスト（**88 本**）、技術ガイド 10 本 | [Colab GPU ブリッジ](docs/colab-gpu-training-bridge.ja.md), [Phase 11 ロードマップ](docs/phase11-natural-language-neural-hls-roadmap.ja.md), [Cerune 要件・監査](docs/phase11-cerune-requirements-and-audit.ja.md) |

### 明示的な未実装・未証明の範囲

- **未実装**: 3 層以上の入れ子 HIR→NN 自動 lowering、Conv / 高階（3 次元以上）テンソル AD、大規模実世界コーパスでの学習、Cerune 本体側の GPU Compute Target 実装（Phase 8a/8b の実測に基づき CPU 実行系最適化を優先・GPU は `T >= 512, d >= 512` 到達時の着手基準を定義済）。未対応の `ir_kind` やスキーマは暗黙近似せず拒否します。
- **未解決の証明義務**: Cerune 実 HIR/Source 意味論↔NEIR（`OPEN-1`）、Mathlib 超越関数・導関数証明（`OPEN-2`）、`FloatLib Binary 11 52` による `f64` 丸め誤差証明（`OPEN-3`）、Cerune 4 経路 `f64` 普遍等価性（`OPEN-4`）、多層 $L \ge 2$ 逆抽出標準形（`OPEN-5`）、ホスト言語 RFC 3629 UTF-8 実装精錬（`OPEN-6`）、AD 勾配計算の形式証明（詳細は [Phase 11 要件・監査](docs/phase11-cerune-requirements-and-audit.ja.md)・[成果総括](docs/research-summary-phase1-to-8b.ja.md)・[NEIR 仕様書](docs/neir-specification.ja.md)・[既知の制約](docs/guide/09-limitations-and-open-questions.ja.md)）。

現在の API や内部表現は研究段階であり、Cerune・Quantelia の発展とあわせて変更される可能性があります。

---

## 試す

目的に応じてリポジトリのルートから実行できます。

### 公開済み 89M モデルバンドルのダウンロード（全 12 モデル・追試＆即チャット用）

同一モデルでの追試・ローカル監査・NABI X-Ray 対話用に、ベースモデルから NABI/ANI 各段階・100 スキル規模・マルチターン SFT モデルまで **全 12 モデル一式** を **GitHub Releases ([`models-v0.1.0`](https://github.com/Cerune-Lang/Nerune/releases/tag/models-v0.1.0))** で公開しています（Git 本体には含めず、SHA-256 チェックサム付きで配布）。

| ファイル | 内容 | サイズ |
| --- | --- | ---: |
| `Nerune-89M-JA-Multi-Turn-v0.1.0.zip` | マルチターン対話 SFT ベースモデル（Colab T4・`val_ppl=8.65`・長文 PPL `18.61`） | 326.1 MB |
| `Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip` | マルチターン＋5 段 NABI Recency SR-Latch 完成品（Nerune 自己紹介・Cerune セルーン紹介・織田信長） | 327.6 MB |
| `Nerune-89M-JA-v0.1.0.zip` | 初代 88.7M 日本語モデル（Colab L4・NABI/ANI 実験ベース・織田信長モデル） | 326.1 MB |
| `Nerune-89M-JA-v0.1.0-{linked,pipeline,latched,srlatch,recency}.zip` | 初代 `v0.1.0` 上の NABI 進化系 5 モデル（フレーズリンク → 2 段直列 → BOS-Sink 持続ラッチ → SR-Latch → 5 段 Recency） | 各 374〜376 MB |
| `Nerune-89M-JA-v0.1.0-{scale-10,scale-50,scale-100,srlatch-scale-100}.zip` | スケーリング検証 4 モデル（10 / 50 / 100 スキル、および 100 スキル × SR-Latch 2 ヘッド自動シャーディング） | 各 372〜387 MB |
| `SHA256SUMS.txt` | 全 12 ファイルの厳密 SHA-256 チェックサム一覧 | — |

```sh
# 欲しいモデルだけ取得する場合（例: Multi-Turn Recency + チェックサム）
gh release download models-v0.1.0 --repo Cerune-Lang/Nerune \
  --pattern "Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip" --pattern "SHA256SUMS.txt" --dir artifacts/models

# 全 12 モデル一括取得＆整合性検証（合計 約 4.4 GB）
gh release download models-v0.1.0 --repo Cerune-Lang/Nerune --dir artifacts/models
(cd artifacts/models && sha256sum -c SHA256SUMS.txt)
```

### 各ソフトウェアの実行例

```sh
# 1. Nerune Studio（Pure Rust ネイティブ IDE & 可視化アプリ）
cargo run --release --manifest-path tools/nerune_studio/Cargo.toml

# 2. Nerune Bundle CLI & Web Chat X-Ray UI（展開済み／zip モデルバンドル向け）
python experiments/model_semantic_ir/nerune_bundle_cli.py inspect path/to/bundle.zip
python experiments/model_semantic_ir/nerune_bundle_cli.py serve-ui path/to/bundle_dir

# 3. Nerune Library（Cerune 実行環境が必要）
cerune run examples/basic_tensor.ceru
cerune run examples/mlp_train.ceru
cerune run examples/tape_and_classification.ceru

# 4. Nerune Compiler & NEIR CLI（Rust 1.98.0 が必要）
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- \
  replay experiments/bidirectional_compiler/observations_neir_v1/S1_roundtrip_direct_patch

# 5. Nerune Verification（Lean 4.36.0 が必要）
(cd experiments/formal_verification && lake build)
python experiments/formal_verification/run_audit.py

# 6. Model Semantic IR Python 実験・相互運用テスト（numpy / scipy が必要）
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
```

開発中の Cerune を使う場合は、環境に合わせて `cerune` を `cargo run --quiet --` などへ置き換えてください。

---

## ドキュメント入口

- **設計・仕様・総括**
  - **[ニューラルネットワーク内部意味差分テストによるモデル意味論発見（研究計画書 & 既存実装棚卸し）](docs/neural-linker-standard-specimen-research-plan.ja.md)**
  - **[Neural ABI（NABI）& Application Neural Interface（ANI）正式仕様書・アーキテクチャ設計書](docs/nabi-ani-specification.ja.md)** / **[88.7M モデル解剖・Neural Linker 実証レポート](docs/nobunaga-89m-model-forensics-and-linking.ja.md)**
  - **[Bidirectional Neural HLS（概念定義）](docs/neural-hls.ja.md)** / **[形式モデル](docs/neural-hls-formal-model.ja.md)** / **[研究ロードマップ（Phase 10a〜10h）](docs/neural-hls-roadmap.ja.md)**
  - **[研究・開発成果総括（Phase 1〜8b）](docs/research-summary-phase1-to-8b.ja.md)**
  - **[NEIR 正式意味論仕様書（Formal Semantics）](docs/neir-formal-semantics.ja.md)** / **[Semantics 階層・双方向分類・再現境界の体系整理](docs/semantics-and-bidirectionality-taxonomy.ja.md)**
  - [Phase 8a/8b スケーリング実測・GPU 導入判断レポート](docs/phase8a-causal-transformer-scaling-and-gpu-assessment.ja.md)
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
