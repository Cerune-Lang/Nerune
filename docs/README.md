# Nerune ドキュメント総合案内（`docs/`）

Nerune（ネルネ）および Cerune（セルーン）連携に関する設計書・仕様書・実機レポート・研究計画・履歴記録の総合索引です。
日本語（`*.ja.md`）を正本とし、必要に応じて英語資料（`*.en.md`）を用意しています。

> [!TIP]
> **初めて読む方へ — 目的別「最初の 3 本」**
> - **全体の仕組みとツール一覧を掴む**: [ルート README](../README.md) → [全体アーキテクチャ・責務分離](architecture-and-roadmap.ja.md)
> - **89M 日本語モデルの解剖・非破壊機能追加・マルチターン実証を見る**: [残差空間の接続規約・スキル結合仕様書](nabi-ani-specification.ja.md) → [88.7M 日本語モデル解剖・機能結合レポート](nobunaga-89m-model-forensics-and-linking.ja.md)
> - **次の研究テーマ（既知の人工回路を使った内部意味差分テスト）を見る**: [ニューラルネットワーク内部意味差分テストによるモデル意味論発見](neural-linker-standard-specimen-research-plan.ja.md)

---

## 1. 現在進行中の研究計画（Active Research）

| 文書 | ステータス | 内容 |
| --- | --- | --- |
| **[ニューラルネットワーク内部意味差分テストによるモデル意味論発見](neural-linker-standard-specimen-research-plan.ja.md)** | **Active** | 静的リンク機構を用いて既知構造の人工回路を学習済みモデル内へ埋め込み、自然学習回路との内部差分比較から意味論的規則を発見する研究計画（Tracr / InterpBench / MIB 対比、既存棚卸し、反証可能仮説 H1〜H6、実験計画 Phase A〜D） |

---

## 2. 現行の正式仕様・理論基盤（Current Specifications — 正本）

| 文書 | 対象領域 | 主な内容 |
| --- | --- | --- |
| **[残差空間の接続規約・スキル結合仕様書](nabi-ani-specification.ja.md)** | 89M 非破壊リンク・状態保持 | 重み行列からのヘッド間通信マップ（RW-PCA）、空き部分空間の抽出、トークン間・ターン間の状態保持回路（ラッチ／上書きリセット）、複数ヘッド自動分割、宣言的スキル定義形式、関連する Lean 4 定理群 |
| **[中間表現（`.neir`）仕様書・スキーマ・観測バンドル設計](neir-specification.ja.md)** | 中間表現・スキーマ | JSON 中間表現フォーマット（区分線形表現・静的形状計算グラフ）、11 本の JSON Schema、CLI、SHA-256 拘束観測バンドル |
| **[中間表現（`.neir`）正式意味論仕様書](neir-formal-semantics.ja.md)** | 形式意味論 | 抽象構文・静的型/形状規則・操作的評価意味論・変更/不変領域の編集契約・Lean 4 定理との対応 |
| **[意味論の階層・双方向性の分類・再現可能／不可能境界の体系整理](semantics-and-bidirectionality-taxonomy.ja.md)** | 理論境界 | 実行／幾何／因果の 3 階層意味論、双方向変換の 4 段階、数学的に越えられない壁（反例群）vs 回転部分空間探索（DAS）等で突破可能な境界 |
| **[プログラム ⇄ ニューラルネットワーク双方向高位合成の概念と位置づけ](neural-hls.ja.md)** | 概念定義 | 高位合成的アプローチの定義、既存ツール（hls4ml / Tracr 等）との差異、4 層概念階層 |
| **[双方向変換・部分再合成の形式モデル](neural-hls-formal-model.ja.md)** | 形式定義 | 順変換・逆抽出・部分再合成・3 段階等価性検証・資源制約の数学的定義 |
| **[Nerune 全体アーキテクチャ・責務分離・二系統ロードマップ](architecture-and-roadmap.ja.md)** | エコシステム設計 | 7 論理責務、Cerune（セルーン）/ Quantelia との責務分離、ライブラリとコンパイラの二系統計画 |
| **[Cerune 汎用 GPU 計算バックエンド設計メモ](cerune-gpu-compute-target-design.ja.md)** | GPU 設計 | 機械学習非依存の GPU 計算ターゲット設計、暗黙の精度低下禁止、固定順序リダクション、CPU 実測に基づく導入基準 |
| **[TorchLean 連携調査・変換境界監査・形式検証設計](torchlean-formal-verification.ja.md)** | 形式検証設計 | TorchLean / FloatLib の一次ソース監査、`f64` 変換境界、独立 Lean 4 検証アーキテクチャ |

---

## 3. 実機レポート・運用ブリッジ・監査（Empirical Reports & Operations）

| 文書 | 対象領域 | 主な内容 |
| --- | --- | --- |
| **[88.7M 日本語モデル（`Nerune-89M-JA-v0.1.0`）解剖・非破壊機能結合レポート](nobunaga-89m-model-forensics-and-linking.ja.md)** | 89M 解剖・リンク実証 | 全 144 ヘッドスキャン、単一ヘッド除去による崩壊実験、未使用 FFN 枠への 5 フレーズ同時結合、ヘッド間通信マップ・状態保持回路・100 スキル規模検証、再現コマンド |
| **[Google Colab（PyTorch GPU）学習 → ローカル推論・監査ブリッジ](colab-gpu-training-bridge.ja.md)** | GPU 学習・公開モデル | `colab/nerune_colab_train.ipynb`、L4（`v0.1.0`）および Tesla T4（`Multi-Turn-v0.1.0`, `val_ppl=8.65`）実測、未使用 FFN 枠の無傷保持、GitHub Releases `models-v0.1.0`（全 12 モデル）追試手順 |
| **[Phase 11 実証に基づく Cerune 本体要件レポート・批判的監査総括](phase11-cerune-requirements-and-audit.ja.md)** | 要件・批判的監査 | Cerune 言語/ランタイム優先度付き要件、1.3M 過学習テストモデルの解剖と反例、未解決の証明義務一覧、Colab GPU 連携契約 |
| **[Phase 11 ロードマップ・実現可能性と批判的整理（Tokenizer・小型 LM・自然言語）](phase11-natural-language-neural-hls-roadmap.ja.md)** | 自然言語展開 | 既存資産監査、先行研究、CPU・UTF-8・BPE・編集・異 Tokenizer 等価性の限界評価と Phase 11a〜11h 完了実績 |
| **[Phase 8a/8b Causal Transformer スケーリング実測・GPU 導入判断レポート](phase8a-causal-transformer-scaling-and-gpu-assessment.ja.md)** | 性能実測 | 1・2・4 層 CPU `f64` 実測、Cerune 4 経路比較、LayerNorm・中間層波及の反例、GPU 導入判断基準 |

---

## 4. 入門ガイド・ソフトウェア別 README（Guides & Tooling）

| 文書 | 内容 |
| --- | --- |
| **[人間向け技術ガイド（Phase 1〜5c 総合入口・10 本構成）](guide/README.ja.md)** | 数学基礎・Phase 1〜5c 解説・IR 仕様・編集チュートリアル・Python/Cerune API・手法選択ガイド・既知の制約 |
| **[Nerune Studio（Pure Rust デスクトップ IDE）README](../tools/nerune_studio/README.md)** | 4 タブ統合 GUI（ソース⇄3 階層 IR⇄NN 編集・非干渉リンク検証・89M 12 層回路マップ・対話＆内部診断）・歯車設定・起動手順 |
| **[双方向コンパイラ & CLI（Rust）README](../experiments/bidirectional_compiler/README.md)** | Cerune HIR ⇄ 3 階層テキスト IR / JSON IR ⇄ NN、解析的非干渉リンク、Pure Rust SHA-256 バンドル監査、50 統合テスト |
| **[独立 Lean 4 形式検証パッケージ README](../experiments/formal_verification/README.md)** | Lean 4.36.0 ゼロ外部依存カーネル、27 モジュール・76 定理 + 12 反例 = 88 宣言の機械検証、公理監査・再現手順 |
| **[Python 実験・89M モデル操作ツール群 README](../experiments/model_semantic_ir/README.md)** | Phase 1〜11h 実験ドライバ、89M バンドル CLI / ブラウザ対話 UI / ヘッド間通信マップ / 非リンク誤発火監査、88 自動テスト |
| **[3 階層テキスト IR サンプル（規則 / 回路 / 演算グラフ）](../examples/ir/README.md)** | 3 階層テキスト構文サンプルと検証コマンド |

---

## 5. 履歴スナップショット・初期設計記録（Historical Snapshots）

> [!NOTE]
> 以下の文書は各マイルストーン完了時点の凍結記録・初期草稿です。記載されている定理数・テスト数・進捗状況は当時のスナップショットであり、最新値は [ルート README](../README.md) および上記 2〜4 節の現行正本を参照してください。

| 文書 | 記録時点 | 内容 |
| --- | --- | --- |
| [研究・開発成果総括（Phase 1〜8b）](research-summary-phase1-to-8b.ja.md) | Phase 8b 完了時点 | Phase 1〜8b 結果マトリクス（当時 49 宣言 / Python 49 本 / Rust 26 本） |
| [双方向高位合成ロードマップ（Phase 10a〜10h）](neural-hls-roadmap.ja.md) | Phase 10h 完了時点 | Phase 1〜10h の到達実績と計画記録（当時 65 宣言） |
| [モデル意味的中間表現 研究設計（Issue #1）](model-semantic-ir-research-design.ja.md) | Phase 1〜3 時点 | Issue #1 提起時の初期研究設計と最小検証プロトコル |
| [横断統合分析とエコシステム還元設計（P3-4）](model-semantic-ir-synthesis-p34.ja.md) | Phase 3 完了時点 | Phase 1〜3 横断の 6 共通原理と Quantelia/Nerune/Cerune 還元設計 |
| [Issue #1 経過報告草稿（日本語）](issue1-progress-report-draft.ja.md) / [English](issue1-progress-report-draft.en.md) | Phase 4c 完了時点 | GitHub Issue #1 向け初期経過報告草稿（Phase 1〜4c + Cerune 再現） |
