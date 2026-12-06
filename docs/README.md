# Nerune ドキュメント案内（`docs/`）

Nerune（ネルネ）および Cerune（セルーン）連携に関する設計メモ・仕様書・実測レポート・研究計画・履歴記録の索引です。
日本語（`*.ja.md`）を主資料とし、必要に応じて英語資料（`*.en.md`）を置いています。

### 読む順番（入口）
1. 全体像・実測結果と反例の総括: [研究範囲・実測結果・反例・先行研究との差分](research-overview.ja.md)
2. 5 モデル横断の実測結論: [5 モデル横断アーキテクチャ監査レポート](cross-architecture-audit-5models.ja.md)
3. 基礎理論検証（柱 1〜4）:
   - [柱 1・柱 2：残差干渉の 2 段階制約付き打ち切り・正規化ヤコビアン・加算バイアス崩壊条件](theory-residual-and-norm-bounds.ja.md)
   - [柱 3：ステートフル $\Sigma_{\text{act}}$-バス分離・雑音増幅補題・有効参加次元と容量スケーリング](theory-stateful-bus-and-capacity.ja.md)
   - [柱 4：自然学習回路 vs 追加回路の内部差分テストと Lean 4 最小形式化コア](theory-differential-and-lean-core.ja.md)
4. 共通 IR 仕様と動かせるオーバーレイ手順: [共通 Model Semantic IR 設計・比較・オーバーレイ実行ガイド](common-model-semantic-ir.ja.md)
5. 個別の詳細監査:
   - [GPT-2 Small 第三者モデル検証レポート](gpt2-small-third-party-audit.ja.md)
   - [言い換え耐性 vs Hard Negative 誤発火トレードオフ監査](paraphrase-generalization-audit.ja.md)
   - [88.7M 日本語モデル解剖・機能結合レポート](nobunaga-89m-model-forensics-and-linking.ja.md)

---

## 1. 全体整理・進行中の研究計画

| 文書 | 内容 |
| --- | --- |
| [研究範囲・実測結果・反例・先行研究との差分](research-overview.ja.md) | 確認できた範囲、確認された反例と限界、既知の数学的性質との切り分け、先行研究（Tracr / InterpBench / DAS / Talking Heads）との差分 |
| [ニューラルネットワーク内部意味差分テストによるモデル意味論発見](neural-linker-standard-specimen-research-plan.ja.md) | 学習済みモデル内部に既知構造の人工回路を配置し、自然学習回路との内部差分・反例から意味論的規則を探る研究計画（反証可能な仮説 H1〜H6） |

---

## 2. 現行の仕様・設計メモ

| 文書 | 対象領域 | 内容 |
| --- | --- | --- |
| [共通 Model Semantic IR 設計・比較・オーバーレイ実行ガイド](common-model-semantic-ir.ja.md) | 共通 IR（89M / GPT-2 / Qwen2.5） | S0/S1/S2 に基づくターゲット非依存意味仕様とモデル固有制約の分離設計、NEIR v2 ブリッジ、2 段階逆変換、および 3 モデルの保存オーバーレイ・CLI / ブラウザ A/B UI 実行手順 |
| [残差空間の接続規約・スキル結合仕様](nabi-ani-specification.ja.md) | 89M 非破壊リンク | 重み行列からのヘッド間通信マップ（RW-PCA）、空き部分空間の抽出、トークン間・ターン間の状態保持回路、宣言的スキル定義形式 |
| [中間表現（`.neir`）仕様書](neir-specification.ja.md) | 中間表現・スキーマ | JSON 中間表現フォーマット（NEIR v1/v2）、JSON Schema、CLI、SHA-256 付き観測バンドル形式 |
| [中間表現（`.neir`）の評価意味論](neir-formal-semantics.ja.md) | 評価意味論 | 抽象構文・静的型/形状規則・評価規則・変更/不変領域の編集契約 |
| [意味論の階層・双方向性の分類・再現境界](semantics-and-bidirectionality-taxonomy.ja.md) | 理論境界 | 実行／幾何／因果の 3 階層（S0/S1/S2）、双方向変換の 4 段階（B1〜B4）、数学的不可能境界と手法で改善できる境界 |
| [双方向高位合成の概念と位置づけ](neural-hls.ja.md) | 概念整理 | 既存ツール（hls4ml / Tracr 等）との差異と概念階層の整理 |
| [双方向変換・部分再合成の形式モデル](neural-hls-formal-model.ja.md) | 定式化 | 順変換・逆抽出・部分再合成・等価性検証・資源制約の定義 |
| [全体アーキテクチャ・責務分離・ロードマップ](architecture-and-roadmap.ja.md) | エコシステム設計 | Cerune（セルーン）/ Quantelia / Nerune の責務分離と開発方針 |
| [Cerune 汎用 GPU 計算バックエンド設計メモ](cerune-gpu-compute-target-design.ja.md) | GPU 設計 | ML 非依存 GPU ターゲット設計、精度低下禁止、CPU 実測に基づく導入条件 |
| [TorchLean 連携調査・形式検証設計](torchlean-formal-verification.ja.md) | 検証設計 | TorchLean / FloatLib の一次ソース調査、`f64` 変換境界、Lean 4 検証構成 |

---

## 3. 実測レポート・運用記録

| 文書 | 対象領域 | 内容 |
| --- | --- | --- |
| [5 モデル横断アーキテクチャ監査レポート](cross-architecture-audit-5models.ja.md) | 5 モデル横断（89M / GPT-2 / Pythia / SmolLM2 / Qwen2.5） | Parallel Residual・RoPE・RMSNorm・SwiGLU・GQA・QKV バイアスまで含めた HF 標準実装照合と Gate 1〜4 横断比較（$\Sigma_{\text{act}}$ 外れ値除外の普遍則、無バイアス射影 SwiGLU ゲート発見） |
| [基礎理論検証（柱 1・柱 2）：残差干渉・正規化ヤコビアン・加算バイアス崩壊条件](theory-residual-and-norm-bounds.ja.md) | 5 モデル横断理論検証 | 6 手法 × $k=2..16$ の残差干渉比較（無制約リーマン幾何平均の GPT-2 反例と 2 段階制約付き打ち切りによる解消）、コード→散文/数学/日本語 OOD 転移、最終段正規化ヤコビアン結合分解、SmolLM2 位置 0 ノルム跳ね上がりによる加算バイアス崩壊基準（$\kappa_t c_t = 1.29 > 0.95$） |
| [基礎理論検証（柱 3）：ステートフル $\Sigma_{\text{act}}$-バス分離・有効参加次元・容量スケーリング](theory-stateful-bus-and-capacity.ja.md) | 3 モデル理論検証（89M / GPT-2 / Qwen2.5） | ネイティブ因果バスコピー Attention ヘッド（Qwen2.5 最低周波数 RoPE ペア含む）の実測と「バスラッチ雑音増幅補題」の反例特定、最終層 `ln2` の有効参加次元 $d_{\text{eff}}$（公称比 `0.3%〜1.7%`）および $K=1..30 \times N_{\text{neg}}=10..100$ 容量相転移 |
| [基礎理論検証（柱 4）：自然学習回路 vs 追加回路の内部差分テストと Lean 4 最小形式化コア](theory-differential-and-lean-core.ja.md) | 2 モデル内部差分（GPT-2 / Qwen2.5）＋ Lean 4 | 同一モデル内での自然回路 vs 追加回路 4 種プローブ比較（全層 FFN ノックアウト・Rank-1 交換による分離と Qwen2.5 Logit-Lens 反例）、柱 1〜3 代数コアの Lean 4 機械検査（`FoundationalBounds.lean`）、および基礎理論 4 柱の統合整理 |
| [言い換え耐性 vs Hard Negative 誤発火トレードオフ監査](paraphrase-generalization-audit.ja.md) | 言い換え耐性（89M / GPT-2） | リーク非混入ベンチマークでの層別 ROC-AUC スキャン、4 系統検出器（単一・複数 OR・重心・対照 Ridge 飽和ランプ）の再現率 vs 誤発火率・Step 1 ドリフト実測 |
| [第三者モデル検証：`openai-community/gpt2`（GPT-2 Small）監査レポート](gpt2-small-third-party-audit.ja.md) | GPT-2 Small 監査 | 元重み無改変での Gate 1〜4 実測（重みのみ空間の外れ値崩壊、GELU 負極小値と鋭さスケーリング、`ln_f` 結合、および $\Sigma_{\text{act}}$ 併用による外れ値除外で Gate 1/4 を回復した追試記録） |
| [88.7M 日本語モデル解剖・機能結合レポート](nobunaga-89m-model-forensics-and-linking.ja.md) | 89M 解剖・リンク | 144 ヘッドスキャン、単一ヘッド除去による崩壊実験、未使用枠への 5 フレーズ結合、通信マップ・状態保持回路・100 スキル規模の実測と再現コマンド |
| [Google Colab GPU 学習 → ローカル推論ブリッジ](colab-gpu-training-bridge.ja.md) | GPU 学習・公開モデル | `colab/nerune_colab_train.ipynb`、L4（`v0.1.0`）と T4（`Multi-Turn-v0.1.0`, `val_ppl=8.65`）の実測、公開モデル `models-v0.1.0` の取得手順 |
| [Phase 11 実証に基づく Cerune 要件・批判的監査](phase11-cerune-requirements-and-audit.ja.md) | 要件・監査 | Cerune 側への要件、1.3M 過学習モデルの反例、未解決の証明義務一覧 |
| [Phase 11 自然言語展開の実現可能性と限界整理](phase11-natural-language-neural-hls-roadmap.ja.md) | 自然言語実験 | UTF-8・BPE・編集・異 Tokenizer 等価性の限界と Phase 11a〜11h の記録 |
| [Phase 8a/8b スケーリング実測・GPU 導入判断](phase8a-causal-transformer-scaling-and-gpu-assessment.ja.md) | 性能実測 | 1・2・4 層 CPU `f64` 実測、Cerune 4 経路比較、LayerNorm・中間層波及の反例、GPU 判断基準 |

---

## 4. 入門ガイド・コンポーネント別 README

| 文書 | 内容 |
| --- | --- |
| [人間向け技術ガイド（Phase 1〜5c・10 本構成）](guide/README.ja.md) | 数学基礎・Phase 1〜5c 解説・IR 仕様・編集チュートリアル・API・既知の制約 |
| [Nerune Studio README](../tools/nerune_studio/README.md) | Pure Rust デスクトップ IDE の機能・表示設定・起動手順 |
| [双方向コンパイラ & CLI（Rust）README](../experiments/bidirectional_compiler/README.md) | 変換・静的結合・SHA-256 監査の仕様、7 種の明示的失敗分類、v0 実測記録 |
| [Lean 4 検証パッケージ README](../experiments/formal_verification/README.md) | 既知性質の機械化範囲、機械検査済み反例、未解決の証明義務、実行手順 |
| [Python 実験・クロスモデル監査・オーバーレイ操作ツール群 README](../experiments/model_semantic_ir/README.md) | Phase 1〜11h 実験、89M バンドル操作 CLI、共通 IR・3 モデルオーバーレイ CLI/UI、5 モデル横断監査・言い換え監査 |
| [3 階層テキスト IR サンプル](../examples/ir/README.md) | 規則・回路・演算グラフのテキスト構文サンプルと検証コマンド |

---

## 5. 履歴スナップショット（過去時点の記録）

以下は過去マイルストーン時点の凍結記録・初期草稿です。最新の数値や状況は [研究範囲と実測まとめ](research-overview.ja.md) および上記 1〜4 節を参照してください。

| 文書 | 記録時点 | 内容 |
| --- | --- | --- |
| [研究・開発成果総括（Phase 1〜8b）](research-summary-phase1-to-8b.ja.md) | Phase 8b 完了時 | Phase 1〜8b の実験結果・反例一覧 |
| [双方向高位合成ロードマップ（Phase 10a〜10h）](neural-hls-roadmap.ja.md) | Phase 10h 完了時 | Phase 1〜10h の実績と計画記録 |
| [モデル意味的中間表現 研究設計（Issue #1）](model-semantic-ir-research-design.ja.md) | Phase 1〜3 時点 | Issue #1 提起時の初期設計と検証プロトコル |
| [横断統合分析とエコシステム還元設計（P3-4）](model-semantic-ir-synthesis-p34.ja.md) | Phase 3 完了時 | Phase 1〜3 横断の原理整理と還元設計 |
| [Issue #1 経過報告草稿（日本語）](issue1-progress-report-draft.ja.md) / [English](issue1-progress-report-draft.en.md) | Phase 4c 完了時 | GitHub Issue #1 向け初期経過報告草稿 |
