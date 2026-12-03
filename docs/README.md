# Nerune documents

Neruneの設計メモを置く場所です。

日本語を主資料とし、必要に応じて対応する英語資料を用意します。

- 日本語: `*.ja.md`
- English: `*.en.md`

Tensorの表現、数値演算、Autogradなど、実装を進めながら必要な設計を追加していきます。

## 文書一覧

- **[ニューラルネットワーク内部意味差分テストとモデル意味論形式検証（研究計画書 & 既存実装棚卸し）](neural-linker-standard-specimen-research-plan.ja.md)**（Neural Linker 標準試料生成、Tracr / InterpBench / MIB との厳密な関係整理、既存資産と限界の棚卸し、反証可能仮説 H1〜H6、3 群対照・無機能デコイ・異構造/重ね合わせ標準試料の段階的実験計画 Phase A〜D）
- **[Nerune Neural ABI（NABI）& Application Neural Interface（ANI）正式仕様書・アーキテクチャ設計書](nabi-ani-specification.ja.md)**（Communication Map・RW-PCA・空きレジスタ空間・BOS-Sink 持続ラッチ・4 段 SR-Latch・5 段 BOS-Clock Recency SR-Latch & Stack `PUSH/POP`・100 スキル多ヘッド自動シャーディング・`nerune-skill-manifest-v1`・Lean 4 定理 T64〜T72）
- **[88.7M「織田信長モデル」（`Nerune-89M-JA-v0.1.0`）解剖・多トークン Neural Linker 実証レポート](nobunaga-89m-model-forensics-and-linking.ja.md)**（全 144 ヘッドスキャン、`L0H2` 単一ヘッド崩壊アブレーション、64 アライン固定プールでの 5 フレーズ同時リンク・`0.0e+00` 非干渉、NABI Communication Map・持続ラッチ・SR-Latch・100 スキル実証、厳密再現コマンド）
- **[Google Colab（PyTorch GPU）大規模学習 → ローカル Nerune モデル確立ブリッジ](colab-gpu-training-bridge.ja.md)**（`colab/nerune_colab_train.ipynb`、PyTorch⇄NumPy 厳密互換、予約デッドレーン保持、`nerune_bundle_cli.py` によるローカル監査・対話）
- **[Phase 11 実証に基づく Cerune 本体要件レポート・批判的監査総括（Phase 11a〜11h）](phase11-cerune-requirements-and-audit.ja.md)**（Cerune 言語/ランタイム優先度付き要件、79/79 Lean 4 定理総括、1.3M「大阪モデル」解剖・反例、`OPEN-1`〜`OPEN-6`、Colab GPU 学習連携契約）
- **[Phase 11 研究ロードマップ・実現可能性と批判的整理（Tokenizer・Tiny LM・自然言語 Neural HLS）](phase11-natural-language-neural-hls-roadmap.ja.md)**（既存資産監査、先行研究、CPU/UTF-8/BPE/編集/異 Tokenizer 限界の批判的評価、Phase 11a〜11h 全完了実績）
- **[Bidirectional Neural High-Level Synthesis（Neural HLS）概念・位置づけ](neural-hls.ja.md)**（定義、hls4ml / Tracr 等との差異、4 層概念階層、Model A vs Model B の中心課題）
- **[Neural HLS 形式モデル（Formal Model）](neural-hls-formal-model.ja.md)**（合成・逆合成・部分再合成・3 段階等価性検証・資源制約の数学的定義）
- **[Neural HLS 研究ロードマップ（Phase 1〜9b 対応・Phase 10a〜10h 計画）](neural-hls-roadmap.ja.md)**（実装済み成果と提案ロードマップの厳密分離）
- **[Nerune 研究・開発成果総括（Phase 1〜8b）](research-summary-phase1-to-8b.ja.md)**（全 Phase 結果マトリクス、Lean 4 定理/反例、3 言語パリティ、GPU 判断総括、未証明義務一覧）
- **[Nerune IR（NEIR）正式意味論仕様書（Formal Semantics）](neir-formal-semantics.ja.md)**（抽象構文・静的型/形状規則・Big-Step 評価意味論・$(E,I,B)$ 編集契約・Lean 4 1 対 1 トレーサビリティ）
- **[Semantics の階層・双方向性の分類・再現可能／不可能境界の体系整理](semantics-and-bidirectionality-taxonomy.ja.md)**（S0–S2 意味論階層、B1–B4 双方向分類、数学的不可能境界 vs DAS 等の突破可能境界）
- **[Phase 8a/8b 学習済み Causal Transformer スケーリング実測・GPU 導入判断レポート](phase8a-causal-transformer-scaling-and-gpu-assessment.ja.md)**（1 層・2 層・4 層 CPU `f64` 実測、Cerune 4 経路比較、CE10/CE11、GPU Go/No-Go 基準）
- **[Nerune 全体アーキテクチャ・責務分離・二系統ロードマップ](architecture-and-roadmap.ja.md)**（7 論理責務・既存コード対応・Cerune 再利用・Quantelia 重複整理・Library / Compiler 独立ロードマップ）
- **[Nerune IR（NEIR / `.neir`）仕様書・JSON 形式統合整理・観測バンドル設計](neir-specification.ja.md)**（公式命名、既存形式棚卸し、9 本の JSON Schema、`nerune-neir` CLI、NEIR v2 / `tensor_graph`、SHA-256 拘束証明書、無損失移行）
- **[Cerune 汎用 Compute Target（GPU）設計メモ](cerune-gpu-compute-target-design.ja.md)**（ML 非依存 GPU Compute Target、暗黙精度低下禁止、固定木リダクション、デバイスメモリ予算、CPU 実測に基づく導入判断）
- **[TorchLean 連携調査・変換境界監査・形式検証設計](torchlean-formal-verification.ja.md)**（TorchLean / FloatLib 一次ソース監査、`f64` 変換境界、既存コード批判的監査、形式検証アーキテクチャ）
- **[独立 Lean 4 形式検証実験パッケージ（`formal_verification`）](../experiments/formal_verification/README.md)**（Lean 4.36.0 ゼロ依存カーネル検証・公理監査・IEEE-754 `f64` 反例・観測バンドル）
- **[最小双方向コンパイラ実験ハーネス（`bidirectional_compiler`）](../experiments/bidirectional_compiler/README.md)**（Cerune 実 HIR ⇄ Model Semantic IR ⇄ 1 隠れ層 ReLU MLP の最小 8 工程・7 失敗分類・Python 学習済みモデル検証・観測バンドル）
- **[Model Semantic IR 人間向け技術ガイド（Phase 1〜5c 総合入口）](guide/README.ja.md)**（再点検・数学解説・Phase 1〜5c 解説・IR 仕様・入門チュートリアル・Python/Cerune API リファレンス・編集手法選択ガイド・制約一覧）
- [Model Semantic IR 研究設計（Issue #1）](model-semantic-ir-research-design.ja.md)
- [Model Semantic IR 横断統合分析とエコシステム還元設計（P3-4）](model-semantic-ir-synthesis-p34.ja.md)
- [Issue #1 経過報告草稿（日本語）](issue1-progress-report-draft.ja.md) / [English](issue1-progress-report-draft.en.md)

