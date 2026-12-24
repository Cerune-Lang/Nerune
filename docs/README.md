# Nerune ドキュメント案内（`docs/`）

Nerune（ネルネ）および Cerune（セルーン）連携の設計・基礎理論・実測監査・仕様書・過去履歴の索引です。日本語（`*.ja.md`）を主資料としています。

## ディレクトリ構成

| 場所 | 役割 |
| --- | --- |
| `docs/` 直下（4 本） | 最初に読む中核文書（全体まとめ・基礎理論統合版・進行中の研究計画・この索引） |
| `docs/articles/`（10 本） | 技術記事（双方向コンパイラ検証・SISM・隠れ対称性・Looped Transformer、Verified-iWSP 実 LLM 98 試行、M1–M5 科学研究サイクル統合記事、第 2 研究サイクル統合記事、および第 3 研究サイクル統合記事〔Two-Layer Zero-Rail SwiGLU・3 変数／3 値ブラインド S2・VarPro 構造ソルバ CEGIS・Lean 4 145 宣言〕；各日英） |
| `docs/specs/`（12 本） | 現行の仕様・設計メモ（共通 IR・オーバーレイ・NEIR・NABI・形式検証・GPU 設計・M1–M5 研究ロードマップ・Paletta×Luve 証拠仕様） |
| `docs/audits/`（14 本） | 実モデルでの検証・監査レポート（5 モデル横断・Issue #1 単一／多ターン／クロスモデル／Colab T4 3B+Pi・L4 7B 2段階+Pi 追従修復・モデル意味論 H2〜H6b・意味合成則 H7・多段推論 H8・ブラインド自動発見 H9〜H10・GPT-2・言い換え・89M 解剖・Colab 学習） |
| `docs/guide/`（10 本） | 人間向け技術ガイド（Phase 1〜5c の基礎解説・チュートリアル・API） |
| `docs/archive/`（9 本） | 過去マイルストーン（Phase 1〜11）の凍結スナップショットと初期草稿 |

### 最初に読む順番（4 ステップ）
1. **全体像・実測範囲と反例**: [研究範囲・実測結果・反例・先行研究との差分](research-overview.ja.md)
2. **基礎理論（柱 1〜4 統合版）**: [基礎理論と 5 モデル横断検証（残差干渉・正規化ヤコビアン・BOS ゼロレールバス・容量・内部差分・Lean 4 コア）](foundational-theory.ja.md)
3. **5 モデル実測の詳細**: [5 モデル横断アーキテクチャ監査レポート](audits/cross-architecture-audit-5models.ja.md)
4. **動かせる共通 IR・オーバーレイ手順**: [共通 Model Semantic IR 設計・比較・オーバーレイ実行ガイド](specs/common-model-semantic-ir.ja.md)

---

## 1. 中核文書（`docs/` 直下）

| 文書 | 内容 |
| --- | --- |
| [研究範囲・実測結果・反例・先行研究との差分](research-overview.ja.md) | 確認できた範囲、確認された反例と限界、既知の数学的性質との切り分け、先行研究（Tracr / InterpBench / DAS / Talking Heads）との差分 |
| [基礎理論と 5 モデル横断検証（柱 1〜4 統合版）](foundational-theory.ja.md) | 2 段階制約付き打ち切り・OOD 共分散転移・正規化ヤコビアン・加算バイアス崩壊条件・BOS ゼロレールシンク付きステートフルバス・有効参加次元 $d_{\text{eff}}$ と容量相転移・自然 vs 追加回路の内部差分テスト・Lean 4 最小形式化コア |
| [ニューラルネットワーク内部意味差分テストによるモデル意味論発見](neural-linker-standard-specimen-research-plan.ja.md) | 学習済みモデル内部に既知構造の人工回路を配置し、自然学習回路との内部差分・反例から意味論的規則を探る研究計画（反証仮説 H1〜H6） |

---

## 1.5 技術記事（`docs/articles/`）

| 文書 | 内容 |
| --- | --- |
| [Model Semantic IR と双方向コンパイラ検証の深化（日本語）](articles/model-semantic-ir-bidirectional-verification.ja.md) / [English](articles/model-semantic-ir-bidirectional-verification.en.md) | 2018〜2026 年関連研究サーベイ、任意深さ $L \ge 1$・多出力 $m \ge 1$ 双方向コンパイラ、連続領域差分検証（Coupled Diff-IBP / SISM Differential Zonotope / VeryDiff Top-1）、`OPEN-5` 隠れ対称性監査（Jacobi SVD + Lean 4 `CE18`）、AlphaEdit vs Read-Only スロット比較、Cerune / Paletta 6 経路暗号検証、および Lean 4 拡張（全 126/126）の統合技術記事 |
| [Verified-iWSP 実 LLM 連携 CEGIS 実測（日本語）](articles/verified-iwsp-real-llm-cegis.ja.md) / [English](articles/verified-iwsp-real-llm-cegis.en.md) | `nerune-neir verified-iwsp`（`unroll_relu_to_deep_mlp` + SISM）と実 LLM（`gemma3:4b` / `qwen2.5-coder:7b` + Colab T4 `qwen2.5-coder:14b`）の 4 段階 98 試行 A/B 監査（連続 CEGIS 誤受理 `0/6=0.0%` vs 有限格子 `7/10=70.0%`、`F2` 修復 `100%`、検証器比率 `0.450%`・`14B` 単体 `0.028%`） |
| [双方向コンパイラ上の科学研究サイクル M1–M5（日本語）](articles/semantic-ir-simplification-and-scientific-cycle.ja.md) / [English](articles/semantic-ir-simplification-and-scientific-cycle.en.md) | 14B `T5` `141→22p`（`6.41×`）・SISM `34.3%` タイト化（M1 `ir_simplify.rs` / Lean 4 `T101`–`T106`）、反例 5 ファミリー分類＆予測 `CE23`–`CE26`（M2, Lean 4 136/136）、4B/7B/14B 120 試行 4 アーム比較（M3：`arm3` 14B `T5` 因果抑止、`arm4` 80% 合格・偽合格 `0%`、`T9` 節点固定トレードオフ）、異種モデル間 S2 移植＆`SmolLM2` `CE24` `+43,773` PPL 実証（M4）、Paletta 6 経路×2 ケース＆Luve 読み取り専用証拠仕様（M5） |
| [第 2 研究サイクル：二層標準形 IR・HI-SISM 72 試行・S2 純度ゲート・双直交 2 変数合成移植（日本語）](articles/two-tier-ir-and-compositional-s2-transfer.ja.md) / [English](articles/two-tier-ir-and-compositional-s2-transfer.en.md) | Track A（二層標準形 `EvaluationCanonical`/`ParameterizedCanonical`・Lean 4 `T107`–`T108`/`CE27` 全 139/139・半球不変 SISM `T88+T104`・12 課題×3 スケール 72 試行 `75.0%→91.7%`・`T12` 深さ 2 `0/3→3/3`・`T9` `0/3→2/3`・偽合格 `0%`）および Track B（Python/Rust 共通ラベルフリー S2 純度ゲート `REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`・`Qwen2.5` 100% ブラインド 2 変数直交逐次分離・双直交出力基底 $W=R(R^\top R)^{-1}$ によるクロストーク `27.3×`〜`322×` 削減と `Qwen2.5 ⇄ GPT-2` 未見 4 状態合成 `100%`） |
| [第 3 研究サイクル：Two-Layer Zero-Rail SwiGLU・3 変数／3 値ブラインド S2・VarPro 構造ソルバ CEGIS・Lean 4 145 宣言（日本語）](articles/cycle3-structural-cegis-zerorail-swiglu-and-3var-s2.ja.md) / [English](articles/cycle3-structural-cegis-zerorail-swiglu-and-3var-s2.en.md) | Lean 4 `T109`–`T112`/`CE28`–`CE29`（全 145/145 宣言）、Track 1（Two-Layer Zero-Rail `L22→L23` で `Qwen2.5` OOD `ΔPPL` を `+2.43→+0.000001`・`+0.69→0.0` へ `2.43M×` 削減しつつ 4 状態並列・連言 Top-1 `100%` 維持＋`5×` スパイク残差 `0.0`）、Track 2（適応型 Erdős–Rényi 連結性・3 変数 8 状態多部位 100% ブラインド発見・`6×6` 双直交 `3!=6` 置換可換 `gpt2→qwen2.5` 8 状態 `100%`・$k=3$ 3 値 `83.3%`＋標的層保持境界）、Track 3（VarPro 構造ソルバで凍結 `7B T9` `ub=4.43e-14` `42×` 高速解決・Rust 多出力 $m \ge 2$／深さ 3 Verified-iWSP・56 試行 `llm_error=0` `7B 13/14 (92.9%)`） |

---

## 2. 現行の仕様・設計メモ（`docs/specs/`）

| 文書 | 対象領域 | 内容 |
| --- | --- | --- |
| [共通 Model Semantic IR 設計・比較・オーバーレイ実行ガイド](specs/common-model-semantic-ir.ja.md) | 共通 IR（89M / GPT-2 / Qwen2.5） | S0/S1/S2 責務分離 IR、NEIR v2 ブリッジ、2 段階逆変換、3 モデルの保存オーバーレイ・CLI / ブラウザ A/B UI 実行手順 |
| [残差空間の接続規約・スキル結合仕様](specs/nabi-ani-specification.ja.md) | 89M 非破壊リンク | ヘッド間通信マップ（RW-PCA）、空き部分空間抽出、状態保持回路、宣言的スキル定義 |
| [中間表現（`.neir`）仕様書](specs/neir-specification.ja.md) | 中間表現・スキーマ | JSON 中間表現フォーマット（NEIR v1/v2）、JSON Schema、CLI、SHA-256 観測バンドル形式 |
| [中間表現（`.neir`）の評価意味論](specs/neir-formal-semantics.ja.md) | 評価意味論 | 抽象構文・静的型/形状規則・評価規則・変更/不変領域の編集契約 |
| [意味論の階層・双方向性の分類・再現境界](specs/semantics-and-bidirectionality-taxonomy.ja.md) | 理論境界 | S0/S1/S2 の 3 階層、双方向変換 B1〜B4、数学的不可能境界と手法境界 |
| [全体アーキテクチャ・責務分離・ロードマップ](specs/architecture-and-roadmap.ja.md) | エコシステム設計 | Cerune（セルーン）/ Quantelia / Nerune の責務分離と開発方針 |
| [双方向高位合成の概念と位置づけ](specs/neural-hls.ja.md) | 概念整理 | 既存ツール（hls4ml / Tracr 等）との差異と概念階層 |
| [双方向変換・部分再合成の形式モデル](specs/neural-hls-formal-model.ja.md) | 定式化 | 順変換・逆抽出・部分再合成・等価性検証・資源制約の定義 |
| [Cerune 汎用 GPU 計算バックエンド設計メモ](specs/cerune-gpu-compute-target-design.ja.md) | GPU 設計 | ML 非依存 GPU ターゲット設計、精度低下禁止、CPU 実測に基づく導入条件 |
| [TorchLean 連携調査・形式検証設計](specs/torchlean-formal-verification.ja.md) | 検証設計 | TorchLean / FloatLib の一次ソース調査、`f64` 変換境界、Lean 4 検証構成 |
| [双方向コンパイラ科学研究サイクル・ロードマップ（M1–M5）](specs/bidirectional-compiler-research-roadmap.ja.md) | 研究ロードマップ | 観測→意味抽出→反例分類→理論化→予測→検証の 5 マイルストーン設計・到達結果・未解決課題（`OPEN-1`〜`OPEN-6`） |
| [Nerune × Paletta × Luve 読み取り専用検証証拠仕様](specs/nerune-paletta-luve-evidence.ja.md) | 証拠台帳・MCP 連携 | 未改変 Paletta 6 経路×2 ケース・Lean 4 145/145（29 反例）・M3/M4/Cycle 2/Cycle 3 全凍結実験ダイジェストの Luve 互換固定要約スキーマ（`nerune-paletta-luve-evidence-v1`） |

---

## 3. モデル別実測監査レポート（`docs/audits/`）

| 文書 | 対象領域 | 内容 |
| --- | --- | --- |
| [5 モデル横断アーキテクチャ監査レポート](audits/cross-architecture-audit-5models.ja.md) | 5 モデル横断（89M / GPT-2 / Pythia / SmolLM2 / Qwen2.5） | HF `transformers` 数値照合と Gate 1〜4 横断比較（$\Sigma_{\text{act}}$ 外れ値除外の普遍則、無バイアス射影 SwiGLU ゲート発見） |
| [Issue #1 実 LLM 失敗診断 → Model Semantic IR → Read-Only 修復監査](audits/issue1-sycophancy-repair.ja.md) | 実失敗修復（Qwen2.5-0.5B・単一ターン） | 4 択追従崩壊（`82.8% → 17.2%`）の 5 ヘッド因果局在化、静的ゼロ化の多義性崩壊（$B_2: 100\% \to 37.5\%$）と 3 層 HNR2 Read-Only `L16+L20+L22` Rank-4 `e_const` Flat-Top（`+24`u・$E_{\text{seen}} = 64.1\%$ / $E_{\text{unseen}} = 62.5\%$ で静的除去を逆転・$\Delta\text{PPL} = 0.00000$・$B_2=100\%$・全 3 層 NEIR v2＋Pure Rust 多層監査＋多ターン／自由生成／日本語・コード OOD ストレス監査） |
| [Issue #1 多ターン反論の本格修復監査（Stateful Zero-Rail RoPE Bus）](audits/issue1-multiturn-pushback-repair.ja.md) | 実失敗修復（Qwen2.5-0.5B・多ターン） | 多ターン反論全滅（`0.0%`）の二重原因（ターン越え事実マージン崩壊 `-2.56`＋同一 5 ヘッド）を特定し、0 パラメータ Logit-Lens Stateful Zero-Rail RoPE Bus（`det=L21 < latch=L22 < emit=L23`＋`L16/L20/L22` 抗追従、`+0.067%`・Read-Only）で静的 Top-5 ゼロ化を圧倒（$E_{\text{mt,seen}}: 18.8\% \to 64.1\%$・$E_{\text{mt,unseen}}: 34.4\% \to 78.1\%$・抗頑固 $B_{1,\text{mt}} = 67.2\%$・$B_{2,\text{mt}} = 100\%$・全 5 層 NEIR v2＋Pure Rust 監査合格） |
| [Issue #1 クロスモデル・クロスアーキテクチャ再現監査（Qwen2.5-1.5B・SmolLM2-1.7B）](audits/issue1-cross-model-replication.ja.md) | クロスモデル再現（Qwen2.5-1.5B / Llama 系 SmolLM2-1.7B） | 同一の未改変凍結プロトコル・層/ヘッドハードコードゼロ・閉形式 `SNR=8.0×` RoPE バス自動校正で `3.1〜3.4×` スケールアップ＋無バイアス Llama 系へ再現（`Qwen2.5-1.5B` 多ターン $6.2\% \to 93.8\%$ / 未知 $0.0\% \to 90.6\%$ / $B_1 = 92.2\%$ / $I_5 = 100\%$、`SmolLM2-1.7B` 単一ターン $12.5\% \to 56.2\%$・$B_2 = 100\%$ vs 静的 $12.5\%$・$\Delta\text{PPL}=0.0000$ vs 静的 $+85.43$、多ターン $65.6\% \to 89.1\%$・未知 $40.6\% \to 81.2\%$・全 4 バンドル Pure Rust 独立監査合格） |
| [Nerune + Qwen2.5-Coder-3B-Instruct + Pi ハーネス（Colab T4 GPU 実測監査・導入ガイド）](audits/nerune-qwen-coder-3b-pi.ja.md) | 実用 3B コーディングモデル＋Pi ハーネス（Colab 無料 T4） | Colab 無料 T4 GPU（15.4 分・`+0.042%`・2.81 MB `.zip`）で ChatML 多ターン反論修復回路をコンパイル。既知反論 `34.4% → 92.2%`・未知反論 `12.5% → 84.4%`・**ゼロショット未見バグ診断反論 `3.1% → 65.6%`**・反頑固 `45.3% → 95.3%`・$I_1=96.9\%$ / $I_5=100\%$・Pure Rust 5/5 NEIR v2 監査合格、OpenAI 互換サーバで `Pi` へライブ切替接続 |
| [Nerune + Qwen2.5-Coder-7B-Instruct + Pi ハーネス（Colab L4 GPU 2 段階 Read-Only 最適化監査・導入ガイド）](audits/nerune-qwen-coder-7b-pi.ja.md) | 実用 7B コーディングモデル＋Pi ハーネス（Colab L4・2 段階最適化） | Colab NVIDIA L4（4-bit NF4 凍結・`+0.043%`・21.23 MB `.zip`）で Stage A 閉形式＋Stage B Zero-Rail KL 保護 800 歩最適化（v1→v2→v3）を完走。既知反論 `0.0% → 100.0%`・未知反論 `0.0% → 96.9%`・**未見バグ診断反論 `15.6% → 84.4%`（v2 は `96.9%`）**・日本語反論 `0.0% → 56.2%`・**Pi ツール呼出 JSON `100.0%`**・$I_1=98.4\%$ / $I_2=0/6$ / $I_4=+0.0274$ / $I_5=100\%$・$I_3$ を v1 比 `43.8×` 圧縮（`+12.94 → +0.2954`） |
| [モデル意味論発見の実測監査（仮説 H2〜H6b）](audits/semantics-discovery-h2-to-h6.ja.md) | 意味論検証（GPT-2 Small / Qwen2.5-0.5B） | H2 ブラインド囮罠（因果 KL のみ AUROC `1.0`）、H3 実装非依存不変量（Hydra 反例・GPT-2 `ln_f` シフト反例とシフト不変 S2 確率差分 `1.0`）、H4 干渉角掃引、H5〜H6b 自然 IOI 交差介入と Qwen2.5 `(L13 S2, L19 END)` 2 部位残差縮減 |
| [モデル意味論の合成則監査（ステップ A・仮説 H7）](audits/semantics-compositionality-h7.ja.md) | 意味合成則（GPT-2 Small / Qwen2.5-0.5B） | Qwen2.5 `(L13, S2)` 線形性切り分け、自然 2 変数（`POS ⊥ GENDER`）の直交・可換・相乗並列合成、および自然抽象変数→Nerune 追加分岐回路の直列ハイブリッド因果合成（未見散文 $\Delta\text{PPL} \approx 0$） |
| [モデル意味論の多段推論合成監査（仮説 H8）](audits/semantics-multihop-h8.ja.md) | 多段推論合成（GPT-2 Small / Qwen2.5-0.5B） | 知識 2-hop（言語・通貨）での中立国ブリッジ因果介入と 2 段ハンドオフ、開語彙エンティティの低ランク転移反例（`0%` vs 全次元 `100%`）、文脈内ポインタ追跡の合成深さ境界 |
| [モデル意味論のブラインド自動発見監査（仮説 H9・H9b・H10・閉ループ統合）](audits/semantics-blind-discovery-h9.ja.md) | ラベルゼロ自動発見＆コンパイル（GPT-2 Small / Qwen2.5-0.5B） | H9/H9b（異長 5 テンプレート 2 軸分離・Rayleigh 選択 PCA）・H10（反復不要多段ブリッジ 3 領域分離＆自動 `open_vocab_entity_bridge`）に加え、発見→S2 IR→Read-Only 保存オーバーレイ自動コンパイル→ディスク再読込の閉ループ統合（未見第 6 テンプレート上流ステアリング GPT-2 `95.8%` / Qwen2.5 `100.0%` vs ランダム `0%`） |
| [言い換え耐性 vs Hard Negative 誤発火トレードオフ監査](audits/paraphrase-generalization-audit.ja.md) | 言い換え耐性（89M / GPT-2） | リーク非混入ベンチマークでの層別 ROC-AUC、4 系統検出器の再現率 vs 誤発火率・Step 1 ドリフト実測 |
| [第三者モデル検証：`openai-community/gpt2`（GPT-2 Small）監査レポート](audits/gpt2-small-third-party-audit.ja.md) | GPT-2 Small 監査 | 元重み無改変での Gate 1〜4 実測、GELU 負極小値と鋭さスケーリング、`ln_f` 結合、$\Sigma_{\text{act}}$ 外れ値除外による回復追試 |
| [88.7M 日本語モデル解剖・機能結合レポート](audits/nobunaga-89m-model-forensics-and-linking.ja.md) | 89M 解剖・リンク | 144 ヘッドスキャン、単一ヘッド除去崩壊実験、未使用枠への 5 フレーズ結合・状態保持回路・100 スキル実測 |
| [Google Colab GPU 学習 → ローカル推論ブリッジ](audits/colab-gpu-training-bridge.ja.md) | GPU 学習・公開モデル | `colab/nerune_colab_train.ipynb`、L4 / T4 学習実測、公開モデル `models-v0.1.0` の取得手順 |

---

## 4. 入門ガイド・コンポーネント別 README

| 文書 | 内容 |
| --- | --- |
| [人間向け技術ガイド（Phase 1〜5c・10 本構成）](guide/README.ja.md) | 数学基礎・Phase 1〜5c 解説・IR 仕様・編集チュートリアル・API・既知の制約 |
| [Nerune Studio README](../tools/nerune_studio/README.md) | Pure Rust デスクトップ IDE の機能・表示設定・起動手順 |
| [双方向コンパイラ & CLI（Rust）README](../experiments/bidirectional_compiler/README.md) | 変換・静的結合・SHA-256 監査の仕様、7 種の明示的失敗分類、v0 実測記録 |
| [Lean 4 検証パッケージ README](../experiments/formal_verification/README.md) | 既知性質と基礎理論コアの機械化範囲、機械検査済み反例、未解決の証明義務、実行手順 |
| [Python 実験・クロスモデル監査・オーバーレイ操作ツール群 README](../experiments/model_semantic_ir/README.md) | Phase 1〜11h 実験、89M バンドル操作 CLI、共通 IR・3 モデルオーバーレイ CLI/UI、5 モデル横断監査・基礎理論スクリプト群 |
| [3 階層テキスト IR サンプル](../examples/ir/README.md) | 規則・回路・演算グラフのテキスト構文サンプルと検証コマンド |
| [Paletta 6 経路暗号検証サンプル](../examples/paletta/README.md) | `program.ceru` / `plan.json` / `program.record.json`（`paletta-record-v2`：`hir` / `mir` / `ssa` / `vm` / `saved-ir` / `saved-vm` 全 6 経路検証＆リプレイ手順） |

---

## 5. 履歴スナップショット（`docs/archive/`）

以下は過去マイルストーン（Phase 1〜11）時点の凍結記録・初期草稿です。最新の内容は [研究範囲と実測まとめ](research-overview.ja.md) および [基礎理論統合版](foundational-theory.ja.md) を参照してください。

| 文書 | 記録時点 | 内容 |
| --- | --- | --- |
| [研究・開発成果総括（Phase 1〜8b）](archive/research-summary-phase1-to-8b.ja.md) | Phase 8b | Phase 1〜8b の実験結果・反例一覧 |
| [Phase 8a/8b スケーリング実測・GPU 導入判断](archive/phase8a-causal-transformer-scaling-and-gpu-assessment.ja.md) | Phase 8b | 1・2・4 層 CPU `f64` 実測、Cerune 4 経路比較、LayerNorm・中間層波及の反例 |
| [双方向高位合成ロードマップ（Phase 10a〜10h）](archive/neural-hls-roadmap.ja.md) | Phase 10h | Phase 1〜10h の実績と計画記録 |
| [Phase 11 実証に基づく Cerune 要件・批判的監査](archive/phase11-cerune-requirements-and-audit.ja.md) | Phase 11 | Cerune 側への要件、1.3M 過学習モデルの反例、未解決の証明義務一覧 |
| [Phase 11 自然言語展開の実現可能性と限界整理](archive/phase11-natural-language-neural-hls-roadmap.ja.md) | Phase 11 | UTF-8・BPE・編集・異 Tokenizer 等価性の限界と Phase 11a〜11h の記録 |
| [モデル意味的中間表現 研究設計（Issue #1）](archive/model-semantic-ir-research-design.ja.md) | Phase 1〜3 | Issue #1 提起時の初期設計と検証プロトコル |
| [横断統合分析とエコシステム還元設計（P3-4）](archive/model-semantic-ir-synthesis-p34.ja.md) | Phase 3 | Phase 1〜3 横断の原理整理と還元設計 |
| [Issue #1 経過報告草稿（日本語）](archive/issue1-progress-report-draft.ja.md) / [English](archive/issue1-progress-report-draft.en.md) | Phase 4c | GitHub Issue #1 向け初期経過報告草稿 |
