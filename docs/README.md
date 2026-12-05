# Nerune ドキュメント総合案内（`docs/`）

Nerune（ネルネ）および Cerune（セルーン）連携に関する設計書・正式仕様・実機レポート・研究計画・履歴スナップショットの総合索引です。
日本語（`*.ja.md`）を正本とし、必要に応じて英語資料（`*.en.md`）を用意しています。

> [!TIP]
> **初めて読む方へ — 目的別「最初の 3 本」**
> - **全体の仕組みとツール一覧を掴む**: [ルート README](../README.md) → [全体アーキテクチャ・責務分離](architecture-and-roadmap.ja.md)
> - **最新 89M モデル・NABI/ANI・マルチターン実証を見る**: [NABI & ANI 正式仕様書](nabi-ani-specification.ja.md) → [88.7M モデル解剖・実証レポート](nobunaga-89m-model-forensics-and-linking.ja.md)
> - **次の研究テーマ（標準試料 × 内部意味差分テスト）を見る**: [ニューラルネットワーク内部意味差分テストによるモデル意味論発見](neural-linker-standard-specimen-research-plan.ja.md)

---

## 1. 現在進行中の研究計画（Active Research）

| 文書 | ステータス | 内容 |
| --- | --- | --- |
| **[ニューラルネットワーク内部意味差分テストによるモデル意味論発見](neural-linker-standard-specimen-research-plan.ja.md)** | **Active** | Neural Linker を「既知標準試料生成装置」とし、同一モデル内で人工回路と自然学習回路を差分比較する研究計画（Tracr / InterpBench / MIB 対比、既存棚卸し、反証可能仮説 H1〜H6、実験計画 Phase A〜D） |

---

## 2. 現行の正式仕様・理論基盤（Current Specifications — 正本）

| 文書 | 対象領域 | 主な内容 |
| --- | --- | --- |
| **[Nerune Neural ABI（NABI）& Application Neural Interface（ANI）正式仕様書](nabi-ani-specification.ja.md)** | 89M リンク・状態機械 | Communication Map・RW-PCA・$G_{\text{NABI}}$ 空きレジスタ空間・BOS-Sink 持続ラッチ・SR-Latch・5 段 BOS-Clock Recency SR-Latch & Stack `PUSH/POP`・100 スキル自動シャーディング・`nerune-skill-manifest-v1`・Lean 4 定理 T64〜T72 |
| **[Nerune IR（NEIR / `.neir`）仕様書・スキーマ・観測バンドル設計](neir-specification.ja.md)** | IR・スキーマ | 公式命名、`nerune-neir-v1` / `v2`（`tensor_graph`）、11 JSON Schema、21 サブコマンド `nerune-neir` CLI、SHA-256 拘束観測バンドル |
| **[Nerune IR（NEIR）正式意味論仕様書（Formal Semantics）](neir-formal-semantics.ja.md)** | 形式意味論 | 抽象構文・静的型/形状規則・Big-Step 評価意味論・$(E,I,B)$ 編集契約・Lean 4 定理 1 対 1 トレーサビリティ |
| **[Semantics の階層・双方向性の分類・再現可能／不可能境界の体系整理](semantics-and-bidirectionality-taxonomy.ja.md)** | 理論境界 | S0–S2 意味論階層、B1–B4 双方向分類、数学的不可能境界（CE1–CE12）vs 手法で突破可能な境界（DAS 等） |
| **[Bidirectional Neural High-Level Synthesis（Neural HLS）概念・位置づけ](neural-hls.ja.md)** | 概念定義 | Neural HLS の定義、hls4ml / Tracr 等との差異、4 層概念階層、Model A vs Model B の中心課題 |
| **[Neural HLS 形式モデル（Formal Model）](neural-hls-formal-model.ja.md)** | 形式定義 | 合成・逆合成・部分再合成・3 段階等価性検証（SEC）・資源制約の数学的定義 |
| **[Nerune 全体アーキテクチャ・責務分離・二系統ロードマップ](architecture-and-roadmap.ja.md)** | エコシステム設計 | 7 論理責務、Cerune（セルーン）/ Quantelia との責務分離、Library / Compiler 二系統ロードマップ |
| **[Cerune 汎用 Compute Target（GPU）設計メモ](cerune-gpu-compute-target-design.ja.md)** | GPU 設計 | ML 非依存 GPU Compute Target、暗黙精度低下禁止、固定木リダクション、CPU 実測に基づく導入基準 |
| **[TorchLean 連携調査・変換境界監査・形式検証設計](torchlean-formal-verification.ja.md)** | 形式検証設計 | TorchLean / FloatLib 一次ソース監査、`f64` 変換境界、独立 Lean 4 検証アーキテクチャ |

---

## 3. 実機レポート・運用ブリッジ・監査（Empirical Reports & Operations）

| 文書 | 対象領域 | 主な内容 |
| --- | --- | --- |
| **[88.7M「織田信長モデル」（`Nerune-89M-JA-v0.1.0`）解剖・多トークン Neural Linker 実証レポート](nobunaga-89m-model-forensics-and-linking.ja.md)** | 89M 解剖・NABI 実証 | 144 ヘッドスキャン、`L0H2` 単一ヘッド崩壊、64 アライン固定プール 5 フレーズ同時リンク、Communication Map・SR-Latch・100 スキル実証、再現コマンド |
| **[Google Colab（PyTorch GPU）大規模学習 → ローカル Nerune モデル確立ブリッジ](colab-gpu-training-bridge.ja.md)** | GPU 学習・公開モデル | `colab/nerune_colab_train.ipynb`、L4（`v0.1.0`）および Tesla T4（`Multi-Turn-v0.1.0`, `val_ppl=8.65`）実測、予約デッドレーン保持、GitHub Releases `models-v0.1.0`（全 12 モデル）追試手順 |
| **[Phase 11 実証に基づく Cerune 本体要件レポート・批判的監査総括（Phase 11a〜11h）](phase11-cerune-requirements-and-audit.ja.md)** | 要件・批判的監査 | Cerune 言語/ランタイム優先度付き要件、1.3M「大阪モデル」解剖・反例、`OPEN-1`〜`OPEN-6`、Colab GPU 連携契約 |
| **[Phase 11 研究ロードマップ・実現可能性と批判的整理（Tokenizer・Tiny LM・自然言語 Neural HLS）](phase11-natural-language-neural-hls-roadmap.ja.md)** | 自然言語 HLS | 既存資産監査、先行研究、CPU/UTF-8/BPE/編集/異 Tokenizer 限界の批判的評価、Phase 11a〜11h 完了実績 |
| **[Phase 8a/8b 学習済み Causal Transformer スケーリング実測・GPU 導入判断レポート](phase8a-causal-transformer-scaling-and-gpu-assessment.ja.md)** | 性能実測 | 1・2・4 層 CPU `f64` 実測、Cerune 4 経路比較、CE10/CE11、GPU Go/No-Go 基準 |

---

## 4. 入門ガイド・ソフトウェア／パッケージ README（Guides & Tooling）

| 文書 | 内容 |
| --- | --- |
| **[Model Semantic IR 人間向け技術ガイド（Phase 1〜5c 総合入口・10 本構成）](guide/README.ja.md)** | 再点検・数学解説・Phase 1〜5c 解説・IR 仕様・入門チュートリアル・Python/Cerune API リファレンス・編集手法選択ガイド・制約一覧 |
| **[Nerune Studio（Pure Rust デスクトップ IDE）README](../tools/nerune_studio/README.md)** | 4 タブ統合 GUI（Source ⇄ 3-Tier IR ⇄ NN IDE・T67 Linker・89M 回路マップ・Chat & Live X-Ray）・歯車設定・起動手順 |
| **[最小双方向コンパイラ & `nerune-neir` CLI（Rust）README](../experiments/bidirectional_compiler/README.md)** | Cerune 実 HIR ⇄ 3 階層テキスト IR（`.arir`/`.ciir`/`.opir`）/ `.neir` ⇄ NN、T67 Neural Linker、Pure Rust SHA-256 監査、50 統合テスト |
| **[独立 Lean 4 形式検証パッケージ（`formal_verification`）README](../experiments/formal_verification/README.md)** | Lean 4.36.0 ゼロ外部依存カーネル、27 モジュール・76 定理（T1〜T72）+ 12 反例（CE1〜CE12）= 88/88 宣言 clean、公理監査・再現手順 |
| **[Model Semantic IR / Neural HLS / NABI Python 実験・ツール群 README](../experiments/model_semantic_ir/README.md)** | Phase 1〜11h 実験ドライバ、89M Bundle CLI / Web Chat X-Ray UI / Communication Map / ストレス監査、88 自動テスト |
| **[3 階層専用テキスト IR サンプル（`.arir` / `.ciir` / `.opir`）](../examples/ir/README.md)** | S2 / S1 / S0 のテキスト構文サンプルと検証コマンド |

---

## 5. 履歴スナップショット・初期設計記録（Historical Snapshots）

> [!NOTE]
> 以下の文書は各マイルストーン完了時点の凍結記録・初期草稿です。記載されている定理数・テスト数・進捗状況は当時のスナップショットであり、最新値は [ルート README](../README.md) および上記 2〜4 節の現行正本を参照してください。

| 文書 | 記録時点 | 内容 |
| --- | --- | --- |
| [Nerune 研究・開発成果総括（Phase 1〜8b）](research-summary-phase1-to-8b.ja.md) | Phase 8b 完了時点 | Phase 1〜8b 結果マトリクス（当時 49 宣言 / Python 49 本 / Rust 26 本） |
| [Neural HLS 研究ロードマップ（Phase 10a〜10h）](neural-hls-roadmap.ja.md) | Phase 10h 完了時点 | Phase 1〜10h の到達実績と計画記録（当時 65 宣言） |
| [Model Semantic IR 研究設計（Issue #1）](model-semantic-ir-research-design.ja.md) | Phase 1〜3 時点 | Issue #1 提起時の初期研究設計と最小検証プロトコル |
| [Model Semantic IR 横断統合分析とエコシステム還元設計（P3-4）](model-semantic-ir-synthesis-p34.ja.md) | Phase 3 完了時点 | Phase 1〜3 横断の 6 共通原理と Quantelia/Nerune/Cerune 還元設計 |
| [Issue #1 経過報告草稿（日本語）](issue1-progress-report-draft.ja.md) / [English](issue1-progress-report-draft.en.md) | Phase 4c 完了時点 | GitHub Issue #1 向け初期経過報告草稿（Phase 1〜4c + Cerune 再現） |
