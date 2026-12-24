# Python 検証実験・クロスモデル監査・オーバーレイ操作ツール群（`experiments/model_semantic_ir`）

[ドキュメント案内](../../docs/README.md) | [5 モデル横断監査](../../docs/audits/cross-architecture-audit-5models.ja.md) | [共通 IR・オーバーレイ手順](../../docs/specs/common-model-semantic-ir.ja.md) | [技術ガイド（Phase 1〜5c）](../../docs/guide/README.ja.md)

このディレクトリは、小規模モデルでの理論・反例検証（Phase 1〜11h）、Nerune 89M 日本語モデル向けの監査・非破壊機能追加ツール群、および 4 系統の第三者公開モデル（GPT-2 Small / Pythia-160M / SmolLM2-135M / Qwen2.5-0.5B）に対する共通 Model Semantic IR・保存オーバーレイ・横断監査ツール群（Python + NumPy、コア推論・監査に PyTorch 不要）を収めています。

### 主なツール群
- 共通 Model Semantic IR & 保存オーバーレイ CLI / ブラウザ A/B UI（89M / GPT-2 Small / Qwen2.5-0.5B 対応）:
  - `common_semantic_ir.py` / `target_adapters.py` / `cross_model_compiler.py`: S0/S1/S2 責務分離 IR、`(E, I, B)` 契約・反事実因果介入検証、2 段階逆変換（B1 計算グラフ復元 / B4 高レベル意味抽出）、NEIR v2 ブリッジ
  - `overlay_bundle.py` / `nerune_overlay_cli.py` / `blind_semantic_compiler.py` / `nobunaga_cross_model_manifests.json`: ベース重み無改変の保存オーバーレイ（`build-nobunaga` / `build-blind-hybrid` / `verify` / `compare` / `chat` / `serve`）および無ラベル発見→S2 IR→保存オーバーレイ閉ループ自動コンパイラ（[閉ループ統合監査](../../docs/audits/semantics-blind-discovery-h9.ja.md)）
- 第三者モデル 5 系統横断監査 & 言い換え耐性監査:
  - `arch_adapters_ext.py` / `run_cross_arch_audit.py` / `verify_ext_reference_parity.py`: Pythia-160M・SmolLM2-135M・Qwen2.5-0.5B の純粋 NumPy 実装、Hugging Face `transformers` 数値照合、Gate 1〜4 横断監査（[5 モデル横断レポート](../../docs/audits/cross-architecture-audit-5models.ja.md)）
  - `gpt2_third_party_audit.py` / `gpt2_cov_subspace_audit.py` / `verify_gpt2_reference_parity.py`: GPT-2 Small Gate 1〜4 監査および $\Sigma_{\text{act}}$ 外れ値除外追試（[GPT-2 監査レポート](../../docs/audits/gpt2-small-third-party-audit.ja.md)）
  - `paraphrase_generalization_audit.py` / `paraphrase_benchmark_frozen.json`: リーク非混入ベンチマークでの層別 ROC-AUC と 4 系統検出器の言い換え vs Hard Negative トレードオフ比較（[言い換え監査レポート](../../docs/audits/paraphrase-generalization-audit.ja.md)）
  - `theory_pillar1_2_audit.py` / `theory_pillar3_stateful_and_scaling.py` / `theory_pillar3c_zero_rail_sink.py` / `theory_pillar3d_multiskill_zero_rail.py` / `theory_pillar4_differential_audit.py`（および対応 `observations_theory_*.json`, `test_theory_*.py`）: 柱 1〜4 基礎理論検証一式（2 段階制約付き打ち切り・正規化ヤコビアン・加算バイアス崩壊基準・1 ヘッド多重化 BOS ゼロレールシンク付きステートフルバス・有効参加次元と容量相転移・自然 vs 追加回路内部差分テスト、[基礎理論統合レポート](../../docs/foundational-theory.ja.md)）
  - `semantics_h2_h3_blind_invariance.py` / `semantics_h5_h6_natural_causal_abstraction.py` / `semantics_h6b_qwen_multisite_ioi.py` / `semantics_stepA_wall2_rank_linearity.py` / `semantics_stepB_wall3_compositionality.py` / `semantics_h8_multihop_composition.py` / `semantics_h9_blind_discovery.py` / `semantics_h9b_multitemplate_rayleigh_pca.py` / `semantics_h10_blind_multihop_bridge.py`（および `observations_semantics_*.json`, `test_semantics_*.py`）: モデル意味論発見 H2〜H10 監査一式（ブラインド囮罠・実装非依存不変量・自然 IOI 多部位残差縮減・自然 2 変数 `POS ⊥ GENDER` 並列合成・自然→追加ハイブリッド合成・知識 2-hop 中間ブリッジ＆開語彙反例・ラベルゼロ部位特定＆2 軸分離・異長 5 テンプレート Rayleigh 選択 PCA・反復トークン不要の自由形式コーパス多段ブリッジ自動発見と S2 契約自動生成、[H2〜H6b](../../docs/audits/semantics-discovery-h2-to-h6.ja.md)・[H7](../../docs/audits/semantics-compositionality-h7.ja.md)・[H8](../../docs/audits/semantics-multihop-h8.ja.md)・[H9〜H10](../../docs/audits/semantics-blind-discovery-h9.ja.md)）
- 89M バンドル統合 CLI と 5 分割モジュール群（`nerune_bundle_cli.py` が薄い CLI 入口・後方互換再エクスポートを担当）:
  - `bundle_runtime.py`: バンドル I/O、`FastF32CausalLM` 高速 KV-Cache 推論、ローカル対話ループ
  - `bundle_slot_pool.py`: 未使用 FFN 枠の探索・64 アライン確保・球面マージン計算
  - `bundle_latch_builder.py`: 低読込エネルギー部分空間基底と状態保持 Attention ヘッド合成（持続 / ターン解除 / 最新ターン優先）
  - `bundle_skill_linker.py`: 単発・フレーズ・2 段パイプライン・宣言マニフェストの静的リンクおよび可逆アンリンク
  - `bundle_audit.py`: SHA-256・未使用 FFN 枠・KV-Cache パリティ検証（`inspect`）、暗記ショートカット監査（`audit`）、ヘッド役割スキャン（`scan-heads`）、リンク済み検証（`verify-skills`）
- 89M ブラウザ対話 & 内部診断 UI（`nerune_chat_ui.py`）、ヘッド間通信マップ（`nabi_comm_map.py`）、非リンク入力ストレス監査（`audit_unlinked_stress.py`）。
- 段階的理論・反例実験（Phase 6a〜11h）: Transformer 回路・LayerNorm 反例（`phase6a/6b`）、VAE/GAN/Diffusion（`phase7a–7c`）、多層 Causal LM と中間層未来波及（`phase8a/8b`）、因果抽象と回転部分空間探索 DAS による暗記モデル棄却（`phase9a/9b`）、順逆変換・部分再合成（`phase10b–10h`）、UTF-8 Byte/BPE Tokenizer・小型チャット・実テキスト因果抽出・異 Tokenizer 等価性（`phase11a–11h`）。
- 回帰確認コマンド: `python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v`
- 実 LLM Verified-iWSP CEGIS ランナー（OpenAI 互換 `/v1/chat/completions`, stdlib のみ）: `run_verified_iwsp_real_llm.py` / `test_verified_iwsp_real_llm.py` / 凍結 3 JSON（`observations_verified_iwsp_real_llm_v1_single_witness.json`, `_v2_multi_witness.json`, `_v3_cot.json`；詳細: [Verified-iWSP 実 LLM 連携記事](../../docs/articles/verified-iwsp-real-llm-cegis.ja.md)）
- M2–M5 & Cycle 2–3 科学研究サイクル実験群:
  - `test_counterexample_taxonomy.py`: 全 29 件の Lean 4 反例（`CE1`–`CE29`）の 5 ファミリー分類整合性テスト
  - `run_verified_iwsp_m3_ablation.py` / `test_verified_iwsp_m3_ablation.py` / 凍結 2 JSON（`observations_m3_iwsp_ablation_local.json` 80 試行・`observations_m3_iwsp_ablation_colab_14b.json` 40 試行）：IR ガイド＆観測反例限定ソルバ分離 4 アーム比較（`T1`–`T10`）
  - `run_m4_cross_model_s2_transfer.py` / `test_m4_cross_model_s2_transfer.py` / `observations_m4_cross_model_s2_transfer.json`: 異種モデル間 S2 移植（GPT-2 ⇄ Qwen2.5 ⇄ SmolLM2）および実 BOS スパイク `CE24` 対照・`H8` 開語彙拒否監査
  - `run_cycle2_two_tier_iwsp.py` / `test_cycle2_two_tier_iwsp.py` / 凍結 2 JSON（`observations_cycle2_two_tier_iwsp_local.json` 48 試行・`observations_cycle2_two_tier_iwsp_colab_14b.json` 24 試行）：Cycle 2 Track A 二層標準形 IR・HI-SISM 12 課題×3 スケール 72 試行アブレーション
  - `run_cycle2_compositional_s2_transfer.py` / `test_cycle2_compositional_s2_transfer.py` / `observations_cycle2_s2_compositional_transfer.json`: Cycle 2 Track B ラベルフリー S2 純度ゲート・100% ブラインド 2 変数直交逐次分離・双直交出力基底による異種モデル間並列／連言合成移植（詳細: [Cycle 2 統合技術記事](../../docs/articles/two-tier-ir-and-compositional-s2-transfer.ja.md)）
  - `run_cycle3_structural_cegis.py` / `test_cycle3_structural_cegis.py` / `observations_cycle3_structural_cegis_local.json`: Cycle 3 Track 3 VarPro 活性集合構造ソルバ（`T110`）・凍結 `7B T9` 因果リプレイ・14 課題（深さ 3 `T13`・2 出力 `T14` 含む）56 試行対照
  - `run_cycle3_zerorail_and_3var_s2.py` / `test_cycle3_zerorail_and_3var_s2.py` / `observations_cycle3_zerorail_and_3var_s2.json`: Cycle 3 Track 1（Two-Layer Zero-Rail SwiGLU `T111`/`CE28` OOD 突破）および Track 2（適応型 Erdős–Rényi 連結性・3 変数 8 状態多部位ブラインド分離＆`6×6` 双直交リンク・3 値 $k=3$ 移植；詳細: [Cycle 3 統合技術記事](../../docs/articles/cycle3-structural-cegis-zerorail-swiglu-and-3var-s2.ja.md)）
  - `build_luve_evidence_bundle.py` / `test_paletta_luve_evidence.py`: Paletta 6 経路×2 ケース・Lean 4 145/145・M3/M4/Cycle 2/Cycle 3 全凍結実験ダイジェストの Luve 互換読み取り専用証拠バンドル生成＆検証（詳細: [M1–M5 統合技術記事](../../docs/articles/semantic-ir-simplification-and-scientific-cycle.ja.md)）

---

## 以下、Phase 1〜5c 基礎検証実験の詳細記録

[Nerune Issue #1](https://github.com/Cerune-Lang/Nerune/issues/1) および [研究設計文書](../../docs/archive/model-semantic-ir-research-design.ja.md) に基づく、小規模 ReLU MLP を対象とした基礎検証実験の記録です。通常の Nerune ライブラリ実装とは分離して、Python（NumPy / SciPy）上で仮説の成立範囲と失敗条件を実測します。

## 実験の構成

2種類の 2次元タスクを並走させ、モデル系統・編集操作・書き戻し方式の比較を行います。

| 項目 | タスク A（2次元区分領域分類） | タスク B（2次元区分線形回帰） |
| --- | --- | --- |
| 定義域 | $x = (x_1, x_2) \in [-1, 1]^2$ | $x = (x_1, x_2) \in [-1, 1]^2$ |
| 出力 | 4クラス（`0=LEFT`, `1=CENTER`, `2=RIGHT`, `3=TOP`） | 連続スカラー $y \in \mathbb{R}$（6つの凸線形領域） |
| 手組み基準モデル | 1隠れ層 ReLU MLP（幅 3、非線形分離構造） | 1隠れ層 ReLU MLP（幅 3、3つのヒンジ超平面） |
| 学習済みモデル | 幅 6・12 × 各 3シード（計 6モデル、Cross-Entropy + L2） | 幅 6・12 × 各 3シード（計 6モデル、MSE + L2） |
| 対称性対照モデル | 各モデルに隠れユニット置換（$S_H$）と正スケーリング（$\mathbb{R}_+^*$）を適用 | 同左 |
| 意味編集（各3種） | `A1`: RIGHT 境界移動 / `A2`: LEFT 境界移動 / `A3`: TOP→LEFT 再割当て | `B1`: 右ヒンジ傾き倍増 / `B2`: 上ヒンジ移動 / `B3`: 左ヒンジ傾き反転 |

### 検証プロトコルとデータリーク防止契約

すべての編集試行は、以下の順序を厳守します。

1. 対象モデル $M_0$ の重みから、正スケーリングと置換を正規化した **Model Semantic IR v0** を抽出する。
2. 独立したホールドアウト集合（4,000 点、seed `20261129`）上で、IR 単独の評価出力と $M_0$ の実出力が一致することを確認する。
3. **重みを変更する前に**、抽出済み IR と編集仕様のみからホールドアウト集合を次の3つへ分割・固定する（境界マージン $\epsilon = 0.04$）。
   - **Effect set ($E$)**：IR が「編集により振る舞いが変わる」と予測する入力集合。
   - **Invariance set ($I$)**：IR が「編集後も振る舞いが変わらない」と予測する入力集合。
   - **Boundary set ($B$)**：境界からマージン $\epsilon$ 未満の近傍入力集合（別枠観測）。
4. 2段階の書き戻し方式を比較実行する。
   - **Stage 1（解析的・直接パッチ）**：IR の正規化超平面と対応ユニット出自から重み・バイアスを直接書き換える。実行前に IR 自身で構造的競合（未整列・分散・多クラス結合等）の有無を予測・警告する。
   - **Stage 2（IR 制約付き最小変更ソルバ）**：固定済みのホールドアウト集合 $E, I, B$ を一切参照せず、IR 自身の規則から独立生成したアンカー格子（$41 \times 41$）上で、正規化パラメータ空間における最小変更最適化（出力層凸最適化＋全層 Adam・L-BFGS-B）を解く。
5. 編集後モデル $M_1$ を事前固定済みの $E, I, B$ で実測し、合格判定（分類は $E, I$ ともに 95% 以上、回帰は $E, I$ ともに MAE 0.05 以下）と失敗分類を記録する。

## 実行とテスト

Python 3.11 以降と `uv` を使用します。

```powershell
# 依存環境の構築
uv sync --project experiments/model_semantic_ir

# 自動検証テスト（Phase 1〜11h・NABI 含む全 88 テスト）
experiments/model_semantic_ir/.venv/Scripts/python.exe -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v

# Phase 1 全実験の実行（observations_phase1.json を出力）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_phase1.py

# Phase 2 全実験の実行（observations_phase2.json を出力）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_phase2.py

# Phase 3 (P3-1) 高次元スケーリング実験の実行（observations_phase3_p31.json を出力）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_phase3_p31.py

# Phase 3 (P3-2) 分布外 OOD 安全性実験の実行（observations_phase3_p32_ood.json を出力）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_phase3_p32_ood.py

# Phase 3 (P3-3) 多層編集部位・層間 Dead-Unit 配線実験の実行（observations_phase3_p33_multilayer.json を出力）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_phase3_p33_multilayer.py

# Phase 4a 厳密 IR v2 監査・交絡分離対照実験・Locked Holdout の実行（observations_phase4a.json を出力）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_phase4a.py

# Phase 4b 汎用 IR 編集 DSL・ブラインド発見・意味複雑度 k=2,4,6 実験の実行（observations_phase4b.json を出力）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_phase4b.py

# Phase 4c RQ5 外部ベースライン・再学習・ファインチューニング比較の実行（observations_phase4c.json を出力）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_phase4c.py

# Phase 5a ノイズ耐性曲線・非区分線形相関表形式タスクの実行（observations_phase5a.json を出力）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_phase5a.py

# Phase 5b 滑らかな非 ReLU 活性化関数（Softplus / GELU / SiLU）連続体実験の実行（observations_phase5b.json を出力）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_phase5b.py

# Phase 5c 深さスケーリング（L=1..4）と深層 Dead チャンネル配線実験の実行（observations_phase5c.json を出力）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_phase5c.py
```

ファイル構成は次のとおりです。

| ファイル | 役割 |
| --- | --- |
| `ir_core.py` | `ReLUMLP`、対称性変換、正規化、Model Semantic IR v0 抽出器、IR 独立評価器 |
| `tasks.py` | タスク A・B の手組みモデル、学習器、意味編集仕様、事前固定 $E/I/B$ 生成 |
| `writeback.py` | Stage 1 解析的パッチ（事前競合予測付き）、Stage 2 IR 制約付きソルバ、評価と失敗分類 |
| `run_phase1.py` | Phase 1 一括実行ドライバ（全 14 モデル＋対称性対照 × 3 編集 × 2 段階） |
| `test_phase1.py` | Phase 1 自動検証テスト（抽出正確性、対称性不変性、不正編集の拒否） |
| `observations_phase1.json` | Phase 1 実行分の観測記録（凍結保存） |
| `phase2_ir_v1.py` | Phase 2（IR v1）：束正規化（H2）、決定境界抽出・Stage 1.5 出力層のみ編集（H1）、死んだユニット再割当て（H3a）、logit 安定化 Stage 2（H3b）、2 隠れ層 MLP と多層正規化 IR（H4b） |
| `run_phase2.py` | Phase 2 一括実行ドライバ（H1〜H4 の全検証） |
| `test_phase2.py` | Phase 2 自動検証テスト（束統合、死んだユニット無漏洩割当て、Stage 1.5、2 層対称性不変性） |
| `observations_phase2.json` | Phase 2 実行分の観測記録（凍結保存） |
| `phase3_highdim.py` | Phase 3（P3-1）：格子不要の一般 $d$ 次元 IR（$\ell_1$ 超立方体解析境界＋モンテカルロ近傍プローブ）、密回転基底タスク、高次元書き戻し |
| `run_phase3_p31.py` | Phase 3（P3-1）高次元スケーリング実験ドライバ（$d = 8, 16, 32$） |
| `test_phase3_p31.py` | P3-1 自動検証テスト（$\ell_1$ 厳密 dead vs 希隅ユニット識別、$d=8, 16, 32$ 対称性・無漏洩編集） |
| `observations_phase3_p31.json` | Phase 3（P3-1）実行分の観測記録（凍結保存） |
| `run_phase3_p32_ood.py` | Phase 3（P3-2）分布外 OOD シェル外挿安全性・dead ユニット OOD 監査ドライバ |
| `test_phase3_p32.py` | P3-2 自動検証テスト（OOD シェル生成、ID dead / OOD 目覚めユニット判定） |
| `observations_phase3_p32_ood.json` | Phase 3（P3-2）実行分の観測記録（凍結保存） |
| `run_phase3_p33_multilayer.py` | Phase 3（P3-3）2 隠れ層 MLP 編集部位比較（L1/L2/L3/全層/層間 Dead-Unit 配線）ドライバ |
| `test_phase3_p33.py` | P3-3 自動検証テスト（2 層ペア dead チャンネル・既存 L1→L2 dead タップ配線） |
| `observations_phase3_p33_multilayer.json` | Phase 3（P3-3）実行分の観測記録（凍結保存） |
| `phase4a_strict_ir.py` | Phase 4a（IR v2）：5 状態厳密ユニット分離（定数活性欠陥修正）、未丸め誤差階層分類、Cerune 整合 5 メタデータ契約、2 隠れ層領域テーブル独立評価器 |
| `run_phase4a.py` | Phase 4a 実行ドライバ（Part A 厳密監査、Part B 交絡分離対照実験、Part C 封印済み Locked Holdout） |
| `test_phase4a.py` | Phase 4a 自動検証テスト（5 状態分離・定数活性修正・誤差階層・2 層領域ミス明示） |
| `observations_phase4a.json` | Phase 4a 実行分の未丸め観測記録 |
| `phase4b_generic_blind.py` | Phase 4b：オラクル非依存の汎用 IR 編集 DSL（`GenericIREditOp`）、ブラインド発見・事後開封スコアラー、一般 $d$ 次元 2 隠れ層 MLP |
| `run_phase4b.py` | Phase 4b 実行ドライバ（ブラインド発見実験＋$d=8$ 固定での $k=2,4,6$ 加法 vs AND/XOR 相互作用スケーリング） |
| `test_phase4b.py` | Phase 4b 自動検証テスト（ゼロ・オラクル汎用編集往復、偽発見・取りこぼし検出） |
| `observations_phase4b.json` | Phase 4b 実行分の未丸め観測記録 |
| `phase4c_baselines.py` | Phase 4c（RQ5）：通常 FT（対象のみ／リプレイ付き）、スクラッチ再学習、ブラックボックス残差アダプタ、時間・勾配回数計測付き IR 方式 |
| `run_phase4c.py` | Phase 4c 実行ドライバ（2D 分類・2D 回帰・16D 回帰・連続 3 編集の 6 方式比較） |
| `test_phase4c.py` | Phase 4c 自動検証テスト（IR 直接編集の勾配評価 0 回・追加パラメータ 0 等の契約検証） |
| `observations_phase4c.json` | Phase 4c 実行分の未丸め観測記録 |
| `phase5a_noisy_curved.py` | Phase 5a：ノイズ耐性評価、相関特徴サンプラ、滑らか曲線リスク関数・Friedman #1 タスク、束細分化指標（$N_{\text{eff}}$・圧縮比）、厳密 IR v2 直接編集／Dead 割当て／Stage 1.5 リッジ回帰 |
| `run_phase5a.py` | Phase 5a 実行ドライバ（Part A ノイズスイープ $\sigma \in [0, 0.20]$＋Part B 非区分線形曲線タスク 2 種） |
| `test_phase5a.py` | Phase 5a 自動検証テスト（相関サンプラ境界・束細分化と代数的自己整合性の分離・Friedman #1） |
| `observations_phase5a.json` | Phase 5a 実行分の未丸め観測記録 |
| `phase5b_smooth_activations.py` | Phase 5b：滑らか活性化連続体（ReLU / Softplus$_\beta$ / GELU / SiLU）、非単調極値 $z^*$ を含む $\ell_1$ 区間上界と $\varepsilon$-準 Dead 認証、鋭さダイヤル $\gamma_{\text{alloc}}$ 割当て |
| `run_phase5b.py` | Phase 5b 実行ドライバ（Part A/B 7 活性化連続体の対称性・テール漏洩比較＋Part C 鋭さダイヤル掃引） |
| `test_phase5b.py` | Phase 5b 自動検証テスト（$S_H$ vs $\mathbb{R}_+^*$ 対称性縮退、GELU/SiLU 非単調極値上界健全性、鋭さダイヤル検証） |
| `observations_phase5b.json` | Phase 5b 実行分の未丸め観測記録 |
| `phase5c_deep_layers.py` | Phase 5c：任意深さ $L$ 層 `DeepReLUMLP`、全層対称性正規化、層別区間境界伝播（IBP）健全 Dead 認証、独立 $L$ 層領域テーブル、$L$ 層孤立 Dead チャンネル鎖 |
| `run_phase5c.py` | Phase 5c 実行ドライバ（$L = 1, 2, 3, 4$ × 加法 3 ヒンジ・相互作用 AND/XOR の 24 モデル比較） |
| `test_phase5c.py` | Phase 5c 自動検証テスト（4 層対称性正規化不変性、4 層 IBP Dead 鎖の ID/OOD 厳密ゼロ漏洩） |
| `observations_phase5c.json` | Phase 5c 実行分の未丸め観測記録 |
| `test_audit_fixes.py` | 監査修正の回帰テスト（空 $E$/$I$ 偽成功拒否、GELU/SiLU 正側内部極値の厳密解析上界） |
| `run_audit_controls.py` | 監査起因の 3 対照実験ドライバ（ペア固定シードノイズ・自然学習滑らかモデル準 Dead・学習時予約レーン＆OOD 目覚め監査） |
| `observations_audit_controls.json` | 監査対照実験の未丸め観測記録 |
| `tutorial_walkthrough.py` | 人間向け入門チュートリアル（手計算モデル＋学習済み曲線モデル失敗拒否）の実行可能スクリプト |

---

## 2026-11-29 の Phase 1 実測結果

環境は Python 3.14.7、NumPy 2.5.5、SciPy 1.18.1（Windows）です。詳細は [observations_phase1.json](observations_phase1.json) に保存しています。

### 1. 抽出忠実度と対称性不変性（RQ1・RQ3）

全 14 モデル（タスク A 7 モデル、タスク B 7 モデル）で次を確認しました。

- **IR 抽出忠実度**：全 14 モデルで、IR 独立評価と生モデル出力の最大誤差は **`0.0`**（分類一致率 100%、回帰最大誤差 0.0）でした。
- **対称性変換に対する正規化 IR 一致**：全 14 モデル（**14/14**）で、隠れユニット置換＋正スケーリング後のモデルから同一の正規化 IR を抽出できました。
- **Stage 1 の対称性同変性**：全 42 編集ケースで、元モデルへの適用と対称性変換モデルへの適用の最大出力差は **`0.0`** でした。

### 2. タスク A（2次元区分領域分類）の双方向編集結果

| モデル系統 | 編集件数 | Stage 1 合格 | Stage 1 平均 Efficacy ($E$) | Stage 1 平均 Locality ($I$) | Stage 2 合格 | Stage 2 平均 Efficacy ($E$) | Stage 2 平均 Locality ($I$) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 手組み（幅 3） | 3 | **3 / 3** | 1.0000 | 0.9949 | **3 / 3** | 1.0000 | 0.9843 |
| 学習済み（幅 6・12 × 3 seed） | 18 | **0 / 18** | 0.4899 | 0.9826 | **18 / 18** | 0.9993 | 0.9899 |

Stage 1 の事前競合予測（Calibration）は、手組み 3 件が `TN_clean_and_passed`、学習済み 18 件がすべて `TP_warned_and_failed` となり、**未警告の失敗（FN）は 0 件**でした。学習済み 18 件の失敗内訳は `insufficient_efficacy` 18 件、`locality_leakage` 2 件、`structural_inseparability` 2 件です。

### 3. タスク B（2次元区分線形回帰）の双方向編集結果

| モデル系統 | 編集件数 | Stage 1 合格 | Stage 1 平均 MAE ($E$) | Stage 1 平均 MAE ($I$) | Stage 2 合格 | Stage 2 平均 MAE ($E$) | Stage 2 平均 MAE ($I$) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 手組み（幅 3） | 3 | **3 / 3** | 0.0000 | 0.0000 | **3 / 3** | 0.0000 | 0.0000 |
| 学習済み（幅 6・12 × 3 seed） | 18 | **15 / 18** | 0.1094 | 0.0492 | **16 / 18** | 0.0055 | 0.0043 |

タスク B の学習済み 18 件では、正常に学習できた 5 モデル（15 件）すべてで Stage 1 が合格し、しかも**不変集合 $I$ 上の誤差が全 15 件で厳密に `0.0`** でした。Stage 1 の事前競合予測は `TN_clean_and_passed` 11 件、`TP_warned_and_failed` 3 件、`FP_warned_but_passed` 4 件（いずれも同一ヒンジを複数ユニットが平行分担していたケース）、**未警告の失敗（FN）は 0 件**でした。

Stage 1・Stage 2 の失敗はいずれも `B_trained_h6_s202` に集中しました。このモデルは学習時に 6 ユニット中 3 ユニットが死んで（`dead = 3`）しまい、元の回帰誤差自体が MAE 0.083 と大きい局所解に陥っていました。`B2`（上ヒンジ移動）は Stage 2 で回復（MAE $E = 0.0070$, $I = 0.0007$）した一方、`B1`（MAE $E = 0.0585$）と `B3`（MAE $I = 0.0522$）は有効ユニット不足により Stage 2 でも合格基準に達しませんでした。

---

## 観測から得られた知見

1. **損失関数とタスク構造が「重みの局所編集可能性」を大きく左右する**
   - MSE で学習した連続区分線形回帰（タスク B）では、勾配法が入力空間の真のヒンジ超平面へ隠れユニットを自然に整列させるため、学習済みモデルでも Stage 1 の直接パッチが 15/18 件（正常学習モデルでは 15/15 件）で成立し、$I$ への漏洩が厳密に 0.0 となりました。
   - 一方、Cross-Entropy で学習した多クラス分類（タスク A）では、決定境界が「クラス間の logit 差が 0 になる場所」だけで決まるため、個々の ReLU ユニットが斜めに傾いたり複数クラスの logit へ同時寄与したりします（`oblique_misalignment`, `multi_class_output_coupling`）。その結果、手組みモデルでは 3/3 成立した Stage 1 直接パッチが、学習済みモデルでは 0/18 となりました。
2. **IR による事前競合警告は全 42 件で未警告の失敗（FN）をゼロに抑えた**
   - ユニットの整列度・分散・多クラス出力結合・大域アフィン結合を IR 上で事前検査することで、Stage 1 が破綻する 21 件すべてを編集実行前に警告できました。
3. **IR 制約付きソルバ（Stage 2）はホールドアウト集合を見ずに双方向性を大幅に回復した**
   - タスク A の学習済みモデルでは、Stage 1（0/18）から Stage 2（18/18、平均 Efficacy 0.9993・平均 Locality 0.9899）へ劇的に改善しました。Stage 2 は固定済み $E, I, B$ を参照していないため、IR の意味規則だけで重み空間の分散表現を再編できたことを示します。
4. **死んだニューロンによる容量不足は Stage 2 でも越えられない構造的限界として現れた**
   - `B_trained_h6_s202` のように死んだユニットが多いモデルでは、既存の生存ユニットを動かすだけでは $E$ と $I$ を両立できないケース（`B1`, `B3`）が観測されました。
5. **分類タスクの Stage 2 における logit 振幅の非一意性**
   - タスク A の学習済みモデルで、Stage 2 の対称性対照テストは合格判定（18/18）こそ元モデルと完全一致しましたが、生 logit の最大差は最大 `94.5` に達しました（タスク B では最大 `0.0037`）。Cross-Entropy 最適化ではクラス判定が飽和した後も logit 振幅方向へパラメータが動きやすく、浮動小数点最下位ビットの差が軌道差として増幅されるためです。

---

## 結果から導いた次期仮説（Phase 2 への問い）

Phase 1 の実測を踏まえ、次の実験サイクルでは以下の4仮説を検証対象とします。

1. **仮説 H1（分類タスク向け「決定境界 IR」とペアワイズ表現）**
   - Cross-Entropy 学習済み分類器で Stage 1 が 0/18 だったのは、IR v0 が「単一 ReLU ヒンジ」を直接編集単位にしたためである。各線形領域 $r$ におけるクラス対の logit 差 $(A_{r,c_1} - A_{r,c_2}) x + (b_{r,c_1} - b_{r,c_2}) = 0$ を IR の一次オブジェクトとして抽出し、決定境界に関与するユニット群へ連立的にパッチを割り当てれば、学習済み分類器でも解析的パッチの有効性が改善するのではないか。
2. **仮説 H2（平行分散ユニットの「束（Plane Bundle）」正規化）**
   - タスク B の幅 12 モデルでは、同じヒンジ超平面を 2〜3 ユニットが分担しても合計寄与の配分で綺麗に編集できた（4 件の FP 警告）。近似的に同一の法線・オフセットを持つユニット群を IR 上で 1 つの意味単位（束）へ集約すれば、表現の簡潔さと事前警告の精度（FP 削減）の両方が向上するのではないか。
3. **仮説 H3（死んだユニットの再利用と Stage 2 の logit 振幅安定化）**
   - `B_trained_h6_s202` のような容量不足ケースで、IR が検出した `dead` ユニットを新しい意味超平面として明示的に再割り当て（ユニット起動）すれば、既存生存ユニットを壊さず Locality 0 に近い編集が可能になるのではないか。また分類 Stage 2 に logit 振幅正則化または KL 距離による $I$ 保存を導入すれば、対称性対照間の生 logit 差も抑えられるのではないか。
4. **仮説 H4（2隠れ層 MLP と連続編集での波及・崩壊）**
   - 1隠れ層から 2隠れ層（入れ子の区分線形折り畳み）へ拡張した場合、および編集を 1 回ではなく 2〜3 回連続適用した場合（Model Editing 研究の Sequential Editing / Forgetting に対応）に、抽出精度・Locality・事前警告の有効性がどう変化するか。

---

## 2026-11-29 の Phase 2 実測結果（IR v1 と H1〜H4）

Phase 1 から導いた4仮説を検証する実験系（`phase2_ir_v1.py`, `run_phase2.py`, `test_phase2.py`）を実装し、Phase 1＋Phase 2 の全 7 テスト通過を確認したうえで本実験を実行しました。詳細は [observations_phase2.json](observations_phase2.json) に保存しています。

### 1. H1・H3b（タスク A：出力層のみ編集 Stage 1.5 と logit 安定化 Stage 2）

| 方式（学習済み 6 モデル × 3 編集 = 18 件） | 合格率 | 内訳・対称性安定性 |
| --- | --- | --- |
| Phase 1 Stage 1（単一ユニット直接パッチ） | 0 / 18 | 斜め境界・多クラス結合により全件失敗（全件事前警告） |
| **Phase 2 Stage 1.5（第1層固定・出力層のみの凸編集）** | **17 / 18** | `A1`: 6/6、`A2`: 6/6、`A3`: 5/6（唯一の失敗は有効境界ユニットが 4 つしかない `A_trained_h6_s202` の `A3`、`locality_I = 0.944`） |
| **Phase 2 Stage 2 安定化版（logit 振幅正則化）** | **18 / 18** | 対称性対照とのクラス一致率は平均 **99.27%**（最小 97.55%）、生 logit 最大差は Phase 1 の `94.54` → **`13.42`** へ約 1/7 に圧縮 |

興味深い対照として、**手組みモデル（幅 3、`A_handcrafted_h3`）では `A1` の Stage 1.5 が失敗（`locality_I = 0.782`）したのに対し、学習済みモデルでは 6/6 全勝**しました。手組み幅 3 は $x_1 \in (0.15, 0.30)$ に境界基底を持たないため第1層固定では新境界を引けない一方、学習済みモデル（幅 6・12）では Phase 1 で邪魔に見えた冗長・斜めユニット群（9〜44 領域）が豊富な区分線形基底を提供し、第1層を凍結したまま出力層の凸最適化だけで境界移動が成立する構造になっていました。

### 2. H2・H3a（タスク B：束正規化と死んだユニットの再割当て）

| 方式（学習済み 6 モデル × 3 編集 = 18 件） | 合格率 | 事前警告・誤差の特徴 |
| --- | --- | --- |
| Phase 1 Stage 1（単一平面単位） | 15 / 18 | `TN: 11`, `TP: 3`, `FP: 4`, `FN: 0` |
| **Phase 2 H2：束正規化 Stage 1（PlaneBundle）** | **15 / 18** | `TN: 14`, `TP: 3`, **`FP: 1`**, `FN: 0`（幅 12 モデルの重複平面を 4→3 束・8→4 束等へ集約し FP 警告を 4→1 へ削減） |
| **Phase 2 H3a：死んだユニット再割当て** | **14 / 14**（適用可能 14/18 件中） | 適用できた全 14 件で **MAE $E = 0.0$・MAE $I = 0.0$・対称性出力差 `0.0`**。Phase 1 で Stage 1・Stage 2 とも失敗した `B_trained_h6_s202`（`dead = 3`）も **3/3 完全無誤差**へ転じた |
| **Phase 2 ハイブリッド方針**（束 Stage 1 → 死んだユニット割当て → Stage 2） | **18 / 18** | タスク B 学習済み全件合格を達成 |

### 3. H4a（連続 3 編集 `E1 -> E2 -> E3` での忘却・保持測定）

同一モデルに対して 3 種の編集を順に適用し（各ステップで IR を再抽出）、最終モデル $M_3$ 上で初期編集の保持率と 3 編集共通の不変領域 $I_{\text{joint}}$ を実測しました。

| タスク・方式 | 対象 4 モデルでの全条件合格 | 注目された挙動 |
| --- | --- | --- |
| タスク A・Sequential Stage 2 安定化 | **4 / 4** | 全モデルで 3 編集完了後も Edit 1・2 の保持率 96.7〜100%、$I_{\text{joint}}$ 維持率 99.4〜100% |
| タスク B・Sequential Stage 2 のみ | **3 / 4** | `B_trained_h6_s202` が連続編集でドリフトし失敗（$I_{\text{joint}}$ MAE `0.149`） |
| **タスク B・Sequential Hybrid** | **4 / 4** | `B_trained_h6_s202` は `B1`（dead 1 個消費）→ `B2`（dead 2 個消費）→ `B3`（Stage 2 フォールバック）と自律遷移し、$M_3$ で全 3 編集 MAE `0.005〜0.006`・$I_{\text{joint}}$ MAE `0.0017` で合格。他の正常 3 モデルは **$I_{\text{joint}}$ MAE `0.0`**（厳密ゼロ漏洩） |

### 4. H4b（2 隠れ層 ReLU MLP `2 -> 6 -> 6 -> out` への拡張）

層1・層2 の同時置換（$S_6 \times S_6$）と正スケーリング（$(\mathbb{R}_+^*)^{12}$）を正規化する多層 IR（合成領域ごとの局所アフィン写像 $A_r = W_3 D_2 W_2 D_1 W_1$）を構築し、各 3 シードの学習済み 2 隠れ層モデルを検証しました。

| タスク（`2 -> 6 -> 6 -> out` × 3 seed） | IR 抽出最大誤差 | 2 層対称性 IR 一致 | 2 層 Stage 2 合格率 | 観測された合成領域数 |
| --- | --- | --- | --- | --- |
| 分類（タスク A） | `0.0` | **3 / 3**（署名差 `0.0`） | **9 / 9**（E: 1.000, I: 0.980〜0.992） | 36〜45 領域 |
| 回帰（タスク B） | `0.0` | **3 / 3**（署名差 `0.0`） | **9 / 9**（MAE E $\le 0.00024$, I $\le 0.00047$） | 8〜25 領域 |

---

## Phase 2 の結果から見えた限界と Phase 3 への問い

Phase 2 により、小規模 1〜2 隠れ層 ReLU MLP における IR 抽出・対称性正規化・ハイブリッド書き戻し・連続 3 編集の成立条件が大きく明確になりました。一方で、次の限界と新しい問いが浮かび上がりました。

1. **問い P3-1（高次元入力へのスケーリング壁）**：2次元入力では $81 \times 81$ の格子サンプリングで線形領域を網羅できたが、入力次元 $d = 8, 16, 64$ になると格子サンプリングは指数爆発して破綻する。格子全探索に依存しない「データ分布・領域近傍サンプリング＋局所制約抽出」による IR 抽出と $E/I$ 固定法が必要になる。
2. **問い P3-2（未知・分布外領域での安全性）**：現在の $E, I$ は $[-1, 1]^2$ 内部で検証しているが、Stage 1.5 や Stage 2 が訓練・アンカー領域の外側（OOD）で意図しない外挿破綻を起こしていないか、IR の三値状態（「存在・不存在・未知」）と結び付けて検証する必要がある。
3. **問い P3-3（多層での解析的パッチ／死んだユニット割当て）**：2 隠れ層モデルでも `L2` に `dead` ユニットが自然発生していた（1〜3 個）。多層ネットワークで「どの層の死んだユニット・部分空間へパッチを割り当てれば最小変更で局所編集できるか」を検証できる。
4. **問い P3-4（Nerune / Quantelia への持ち帰り判断）**：Phase 1〜2 で有効性が確認できた抽象化（対称性正規化、死んだユニット検出、事前固定 $E/I/B$ による双方向反証ハーネス）のうち、どれを Nerune / Quantelia 側の観測・テスト設計へ還元できるかを整理する段階に入っている。

---

## 2026-11-29 の Phase 3（P3-1）実測結果：高次元入力スケーリング（$d = 8, 16, 32$）

2 次元格子全探索を完全に廃止し、超立方体 $[-1, 1]^d$ 上の厳密な $\ell_1$ ノルム解析境界（$\max (w_i \cdot x + b_i) = \|w_i\|_1 + b_i$）とモンテカルロプローブ（4,096 点）を組み合わせた一般 $d$ 次元 IR を構築しました。座標スパース性に逃げないよう、QR 分解で作った密な直交回転方向 $(u_1, u_2) \in \mathbb{R}^d$ 上へタスク A・B を埋め込み、幅 12 × 各 3 シードで検証しました。詳細は [observations_phase3_p31.json](observations_phase3_p31.json) に保存しています。

### 次元別サマリー（幅 12 × 3 seed × 2 編集 = 各 6 件）

| 次元 $d$ | 分類 対称性 | 分類 Stage 1.5（第1層固定） | 分類 Stage 2（全層 MC） | 回帰 対称性 | 回帰 希隅ユニット数 | 回帰 Bundle Stage 1 | 回帰 厳密 Dead 割当て | 回帰 Stage 2（全層 MC） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **$d = 8$** | 3 / 3 | 5 / 6 | **6 / 6** | 3 / 3 | 1 | **6 / 6**（FN 0） | **6 / 6** | **6 / 6** |
| **$d = 16$** | 3 / 3 | 4 / 6 | **6 / 6** | 3 / 3 | 2 | **6 / 6**（FN 0） | **6 / 6** | **6 / 6** |
| **$d = 32$** | 3 / 3 | **4 / 6** | 3 / 6 | 3 / 3 | **5** | **6 / 6**（FN 0） | **5 / 5** | **6 / 6** |

### P3-1 から得られた重要知見

1. **幾何学的直接編集は次元の呪いに不変、有限サンプル最適化（Stage 2）は高次元過学習で劣化する**
   - 回帰の **Bundle Stage 1** は $d = 32$（無関係なノイズ次元が 30 次元）でも真の法線との余弦類似度 `1.000`・$I$ 漏洩厳密 `0.0` で **18 / 18 全勝**し、**厳密 dead ユニット割当て**も適用可能 **17 / 17 全勝**（誤差 `0.0`）でした。
   - 一方、分類の $d = 32$ では、全層 Stage 2（第1層 384 パラメータを約 165 個の $E$ アンカー点で最適化）が過学習して **`3 / 6` へ低下**し、第1層を凍結した **Stage 1.5（出力層 48 パラメータのみ、`4 / 6`・`A1` は 3/3）を下回る逆転現象**が観測されました。
2. **「経験的に未発火（希隅）」と「解析的に dead」の分離が次元増加に伴い必須になる**
   - 回帰モデルでプローブ 4,096 点中 1 度も発火しないのに $[-1, 1]^d$ の極端な角では発火し得る希隅ユニット（`empirically_dead_rare_corner`）が、$d = 8 \to 16 \to 32$ で **`1 → 2 → 5` 個**へ単調増加しました。
   - `B_d32_h12_s303` では厳密 `provably_dead` が 1 個、希隅が 3 個であり、$\ell_1$ 境界による厳密判定のおかげで希隅ユニットを誤って破壊せず `B2` の dead 割当てを安全に拒否できました。

---

## 2026-11-29 の Phase 3（P3-2）実測結果：分布外（OOD）外挿安全性と三値認識

訓練・アンカー定義域 $D_{\text{ID}} = [-1, 1]^d$ の外側シェル $D_{\text{OOD}} = [-2, 2]^d \setminus [-1, 1]^d$ に対し、2D と 16D で各書き戻し方式の ID / OOD 挙動と dead ユニットの定義域依存性を実測しました。詳細は [observations_phase3_p32_ood.json](observations_phase3_p32_ood.json) に保存しています。

### ID vs OOD 比較（幅 12 × 3 seed × 2 編集の平均値）

| 次元・タスク | 方式 | ID Efficacy / MAE $E$ | OOD Efficacy / MAE $E$ | ID Locality / MAE $I$ | OOD Locality / MAE $I$ |
| --- | --- | --- | --- | --- | --- |
| **2D 分類** | Stage 1.5（第1層固定） | 0.9995 | **0.8814** | 0.9873 | **0.9658** |
| **2D 分類** | Stage 2（全層ソルバ） | 1.0000 | 0.7844 | 0.9939 | 0.9164 |
| **16D 分類** | Stage 1.5（第1層固定） | 0.9853 | **0.9590** | 0.9495 | 0.9374 |
| **16D 分類** | Stage 2（全層ソルバ） | 0.9973 | 0.9396 | 0.9732 | 0.9413 |
| **2D 回帰** | Bundle Stage 1 | 0.00066 | 0.00091 | **0.00000** | **0.00000** |
| **2D 回帰** | Dead-Unit 割当て | **0.00000** | 0.00023 | **0.00000** | **0.00000** |
| **2D 回帰** | Stage 2（全層ソルバ） | 0.00015 | 0.00106 | 0.00012 | 0.00039 |
| **16D 回帰** | Bundle Stage 1 | 0.00029 | 0.00037 | **0.00000** | **0.00000** |
| **16D 回帰** | Dead-Unit 割当て | **0.00000** | **0.00000** | **0.00000** | **0.00000** |
| **16D 回帰** | Stage 2（全層ソルバ） | 0.00012 | 0.00036 | 0.00007 | 0.00016 |

### P3-2 から得られた重要知見

1. **第1層を動かす全層 Stage 2 は ID では完璧に見えても OOD で大きく外挿崩壊する**
   - 2D 分類で Stage 2 は ID で Efficacy `1.000`・Locality `0.994` を出しながら、OOD では Efficacy `0.784`（−21.6%）・Locality `0.916`（−7.8%）へ劣化しました。第1層超平面を有限アンカーで傾けると、半径 $\|x\|$ に比例して OOD 側でズレが増幅するためです。
   - 一方、第1層を固定した Stage 1.5 は OOD Efficacy `0.881`・Locality `0.966` と明確に高い外挿耐性を保ち、回帰の **Bundle Stage 1** に至っては 2D・16D ともに **OOD 上でも不変集合 $I$ の誤差が厳密に `0.0`** でした。
2. **「ID で厳密 dead」でも「OOD で目覚める」ユニットが実在し、定義域付きの三値認識が不可欠である**
   - 回帰 3 モデル合計で、$D_{\text{ID}}$ 上は厳密 dead だが $D_{\text{OOD}}$ で活性化するユニット（`id_dead_wakes_in_ood`）が 2D で **1 個**（2D での Dead-Unit 割当て OOD MAE $E = 0.00023$ の原因）、16D で **2 個**観測されました。
   - つまり、IR の性質（dead / always-on / 局所規則）は必ず**保証する定義域 $D$ と組にして記述し、$D$ の外側は明示的に `unknown` として扱う**必要があります。

---

## 2026-11-29 の Phase 3（P3-3）実測結果：2 隠れ層 MLP の編集部位比較と層間 Dead-Unit 配線

`2 -> 6 -> 6 -> out` の学習済みモデル（分類・回帰各 3 シード × 3 編集 = 各 9 件）に対し、編集する層を固定分離して ID と OOD を同時に比較しました。詳細は [observations_phase3_p33_multilayer.json](observations_phase3_p33_multilayer.json) に保存しています。

### 編集部位別の比較（2 隠れ層 × 3 seed × 3 編集 = 各 9 件）

| タスク | 編集部位 | ID 合格率 | ID → OOD Efficacy / MAE $E$ | ID → OOD Locality / MAE $I$ | 平均パラメータ変化 (L2) |
| --- | --- | --- | --- | --- | --- |
| **分類** | `layer1_only` | 8 / 9 | 0.9982 → 0.8143 | 0.9678 → 0.9187 | 2.93 |
| **分類** | **`layer2_only`**（中間層） | **9 / 9** | 0.9998 → 0.7717 | 0.9859 → 0.9456 | **2.38**（最小） |
| **分類** | `layer3_readout_only`（出力層） | 6 / 9 | 0.9608 → **0.8750** | 0.9772 → **0.9756** | 98.68 |
| **分類** | `full_network` | **9 / 9** | 1.0000 → 0.8684 | 0.9875 → 0.9520 | 4.20 |
| **回帰** | `layer1_only` | 8 / 9 | 0.01753 → 0.16325 | 0.01134 → 0.03511 | 5.46 |
| **回帰** | `layer2_only` | 5 / 9 | 0.03144 → 0.20756 | 0.02464 → 0.08870 | 2.05 |
| **回帰** | `layer3_readout_only` | 6 / 9 | 0.03642 → 0.09730 | 0.01650 → 0.02014 | 3.55 |
| **回帰** | `full_network` | **9 / 9** | 0.00010 → 0.08969 | 0.00015 → 0.00128 | 0.66 |
| **回帰** | **`dead_channel_alloc`**（層間配線） | **6 / 6**（適用 6/9 件中） | **0.00056 → 0.00127** | **0.00000 → 0.00000** | — |

### P3-3 から得られた重要知見

1. **多層分類における「層ごとの責務の分化」**
   - 最小パラメータ変更で ID 編集を通すなら**中間層（`layer2_only`: 9/9、L2 `2.38`）**が最良でした。
   - 一方、OOD 外挿の安全性（Locality `0.9756`、ID→OOD 劣化ほぼゼロ）では**出力層（`layer3_readout_only`）**が最良であり、入力直後の **`layer1_only`** は下流の折り畳み全体へ波及して ID・OOD とも Locality が最も劣化しました。
2. **多層回帰における「層間 Dead-Unit 配線」の圧倒的な OOD 優位性**
   - 適用可能な 6/9 件（L1・L2 ペア dead チャンネル 5 件＋既存整列 L1 ユニットから L2 dead ユニットへのクロスレイヤータップ 1 件）すべてで、**ID・OOD ともに $I$ 漏洩厳密 `0.0`**、OOD MAE $E$ も `0.00127`（`full_network` の `0.08969` と比べ約 70 倍高精度）を達成しました。

---

## P3-4 横断統合分析とエコシステム還元設計

Phase 1・Phase 2・Phase 3（P3-1〜P3-3）の全結果から抽出された 6 つの共通原理と、Quantelia / Nerune / Cerune への還元設計（優先プリミティブと 4 つの実験モジュール要件）は、[Model Semantic IR 横断統合分析とエコシステム還元設計（P3-4）](../../docs/archive/model-semantic-ir-synthesis-p34.ja.md) にまとめました。

---

## 2026-11-29 の Phase 4a 実測結果（IR v2 厳密化・交絡分離・Locked Holdout）

[研究設計文書の第 10 節・第 11 節](../../docs/archive/model-semantic-ir-research-design.ja.md) に記録した外部レビューの独立検証を受け、既存の Phase 1〜3 成果物を一切改変せず凍結保存したまま、Phase 4a（`phase4a_strict_ir.py`, `run_phase4a.py`, `test_phase4a.py`）を追加実装・実行しました。全 16 自動テストが通過し、未丸め生値を [observations_phase4a.json](observations_phase4a.json) へ記録しています。

### 修正前後の差異（Phase 1〜3 → Phase 4a IR v2）

| 項目 | Phase 1〜3（凍結版） | Phase 4a（IR v2）での改善と根拠 |
| --- | --- | --- |
| ユニット状態分類 | `n2 < norm_tol`・`max_cube <= 0`・`v_eff < output_tol` を `provably_dead` へ混在（$w=0, b>0$ の定数活性を誤分類する潜在欠陥あり） | `mathematically_dead` / `constant_active` / `mathematically_always_on` / `exact_zero_output` / `negligible_contrib`（誤差上界付き）/ `empirically_unobserved_rare_corner` / `observed_boundary` へ厳密分離。定数活性欠陥を `test_phase4a.py` で回帰防止。 |
| 誤差の数値記録 | `round(..., 6)` / `round(..., 12)` により $10^{-16} \sim 10^{-14}$ が `0.0` と表記 | IEEE 754 float64 生値をそのまま保存し、`exact_zero` / `machine_precision` ($\le 10^{-12}$) / `within_tolerance` / `exceeds_tolerance` の 4 階層を明示記録。 |
| 2 隠れ層 IR 評価 | `canon_model.forward(X)` のみ（領域取りこぼしが見えない） | `evaluate_canon_model(X)` と独立の `evaluate_region_table(X)`（未観測パターンを `unknown_region` として明示計上）へ分離。 |

### Part A：2 層独立領域テーブル網羅性と高次元 5 状態監査（未丸め実測）

- **2 隠れ層モデルのプローブ密度と未観測領域率（5,000 点評価）**：
  - `2L_reg_s101`：`steps = 21` で `1.620%`（81/5000 点）→ `steps = 41` で `0.840%`（42/5000 点）→ `steps = 81` で `0.000%`（0/5000 点）。
  - `2L_cla_s202`：`steps = 21` で `0.460%` → `steps = 41` で `0.020%` → `steps = 81` でも **`0.020%`（1/5000 点）** の微小スリバー領域が残存することを明示的に検出。
  - ヒット領域上の最大誤差はすべて **`machine_precision`**（回帰 $7.77 \times 10^{-16} \sim 1.11 \times 10^{-15}$、分類 $4.26 \times 10^{-14} \sim 5.68 \times 10^{-14}$）。
- **高次元 5 状態監査（$d = 8, 16, 32$）**：
  - 全 9 モデルで `constant_active = 0`・`exact_zero_output = 0`・`negligible_contrib = 0` であり、正規化平面評価の最大誤差は $8.88 \times 10^{-16} \sim 1.55 \times 10^{-15}$（`machine_precision`）、4,096 点プローブ領域テーブルの未観測率は $0.000\% \sim 0.100\%$ でした。

### Part B：損失関数 vs タスク構造の交絡分離対照実験

#### 4a-1：同一の 4 出力モデル（`2 -> 12 -> 4`）・同一の `argmax` 分類編集（5 seed × 2 編集 = 10 件）

| 訓練損失（同一構造・同一教師） | Bundle Stage 1 合格 | Stage 1 平均 `best_cos` | Stage 1 平均 Eff / Loc | Stage 1.5（出力層のみ）合格 | Stage 2 全層合格 |
| --- | --- | --- | --- | --- | --- |
| **`Cross-Entropy`**（順位のみ拘束） | **0 / 10** | 0.9856 | 0.201 / 1.000 | **9 / 10** | 10 / 10 |
| **`MSE-on-Logits`**（連続 logit 値を拘束） | **10 / 10** | **0.9999999** | **1.000 / 1.000** | 7 / 10 | 10 / 10 |

#### 4a-2：同一の 1 出力 2 値分類モデル（`2 -> 12 -> 1`）・同一の境界移動編集（5 seed = 5 件）

| 訓練損失（同一 1 出力 2 値分類） | Bundle Stage 1 合格 | Stage 1 平均 `best_cos` | Stage 1 平均 Eff / Loc |
| --- | --- | --- | --- |
| **`BCE`（Binary Cross-Entropy）** | **1 / 5** | 0.9559 | 0.646 / 0.994 |
| **`Squared Hinge`（有界マージン）** | **2 / 5** | 0.9728 | 0.734 / 1.000 |
| **`MSE-on-Margin`（連続マージン値）** | **5 / 5** | **0.999999994** | **1.000 / 1.000** |

**交絡分離で確定した事実**：出力次元（4 vs 1）や `argmax` の不連続性ではなく、**損失関数による幾何的拘束の強さ（順位のみ ＜ 有界マージン ＜ 連続関数値）**が単調に隠れユニットの超平面整列度と Stage 1 直接編集性を決定しています。さらに 4a-1 では、連続値拘束（`MSE-on-Logits`）で冗長な斜めユニットが消えると、Stage 1 は `10/10` になる反面、Stage 1.5（出力層のみ）は `9/10 → 7/10` へ下がる**構造的双対性**が実証されました。

### Part C：封印済み独立評価スイート（Locked Holdout、1 回限り実行）

Phase 1〜3 で未使用の $37^\circ$ 回転 4 ヒンジ回帰（$d = 2$ および未検証次元 $d = 12$）、未知シード `(801..805)`、未知ホールドアウト集合（5,000 点）に対し、固定済みハイパーパラメータのまま 1 回だけ評価しました。

| 封印済み未知タスク（各 5 seed × 2 編集 = 10 件） | Bundle Stage 1 | 未警告失敗（FN） | 純粋 `mathematically_dead` 割当て | Stage 2 | ハイブリッド |
| --- | --- | --- | --- | --- | --- |
| **`locked_4hinge_d2`**（$37^\circ$ 斜め 4 ヒンジ） | **10 / 10** | **0** | **10 / 10** | **10 / 10** | **10 / 10** |
| **`locked_4hinge_d12`**（12D 密回転 4 ヒンジ） | **10 / 10** | **0** | **9 / 9** | **10 / 10** | **10 / 10** |

---

## 2026-11-29 の Phase 4b 実測結果（汎用 IR 編集 DSL・ブラインド発見・相互作用スケーリング）

オラクル法線やタスク固有関数を完全に排した **汎用 IR 編集 DSL（`GenericIREditOp`）** を実装し、正解規則を伏せたブラックボックスモデルからのブラインド発見実験および、入力次元 $d = 8$ 固定のまま有効意味次元 $k = 2, 4, 6$ と規則間相互作用（AND / XOR）を増やすスケーリング実験を実施しました。全 18 自動テストが通過し、未丸め生値を [observations_phase4b.json](observations_phase4b.json) に保存しています。

### 1. ブラインド発見実験（$d = 6$、重みと定義域のみ入力・正解は事後開封）

| 秘密のモデル系統（各 3 seed） | 再現率 (Recall) | 適合率 (Precision) | 平均偽発見数 (FP) | 汎用 IR 編集（オラクル非依存） |
| --- | --- | --- | --- | --- |
| **`secret_4hinge_mse`**（1 層・連続 MSE） | **1.000** | **1.000** | **0.0** | Bundle パッチ `6/6`・厳密 Dead `3/3`・Stage 2 `3/3` |
| **`secret_3hinge_bce`**（1 層・順位 BCE） | **1.000** | **0.274** | **8.0** | 偽束が多数混在し、出力ノルムのみでは真の 3 規則と区別不能 |
| **`secret_xor_2layer`**（2 層・連続 XOR $|a-b|$） | **1.000** (L1) | 0.800 (L1) | 1.0 | 2 層 XOR でも Layer 1 で基底方向 2 本を全件回収 |

### 2. 有効意味複雑度 $k = 2, 4, 6$ のスケーリング（入力次元 $d = 8$ 固定、4,096 点プローブ）

| 意味複雑度 $k$ | 加法 1 層：領域数 | 加法 1 層：未観測率 | 加法 1 層：ブラインド Recall / 汎用編集 | 相互作用 AND/XOR 2 層：領域数 | 相互作用 2 層：未観測率 | 相互作用 2 層：L1 ブラインド Recall |
| --- | --- | --- | --- | --- | --- | --- |
| **$k = 2$**（AND 1 対） | 19.0 | 0.07% | **1.000** (`2/2`) | 17.5 | 0.00% | **0.000**（オラクル MAE `0.00022`） |
| **$k = 4$**（AND 1 対＋XOR 1 対） | 28.5 | 0.05% | **1.000** (`2/2`) | **221.0** | **2.19%** | 0.375（XOR 対のみ回収） |
| **$k = 6$**（AND 2 対＋XOR 1 対） | 140.0 | 0.60% | **1.000** (`2/2`) | **633.5**（最大 873） | **6.52%**（最大 9.38%） | 0.583 |

### Phase 4b で明確になった成立条件と崩壊境界

1. **成立領域**：連続値拘束（MSE）＋加法独立構造であれば、正解規則をまったく知らなくても、重みのみから秘密の規則数・回転方向・しきい値を **適合率 1.0・再現率 1.0・偽発見 0** で発見でき、タスク非依存の汎用 IR 編集 DSL で書き戻し往復も 100% 成立した。
2. **崩壊境界 1（順位損失での偽発見爆発）**：BCE のような順位損失では再現率 1.0 の裏で偽束が平均 8 個混入（適合率 0.274）し、重み側のノルムだけでは「真の意味単位」と「余剰の斜め基底」をブラインドに分離できない。
3. **崩壊境界 2（多層相互作用での非一意分解と領域数爆発）**：$k = 2$ の連続 AND（$\min(\operatorname{ReLU}(z_0), \operatorname{ReLU}(z_1))$）では、2 層モデルが誤差 `0.00022` をわずか 2 本の L1 束で実現していながら人間の書いた $(u_0, u_1)$ とは異なる等価な多層分解（Layer 1 での符号反転・線形再結合を Layer 2 で補償）を学習したため、Layer 1 束のブラインド再現率が `0.000` になった。また $k = 2 \to 4 \to 6$ の相互作用増加に伴い観測領域数が `17.5 → 221 → 633.5`（最大 873）・未観測領域率が最大 `9.38%` へ急増し、明示的領域テーブル列挙の組合せ的限界が実測された。

---

## 2026-11-29 の Phase 4c 実測結果（RQ5：外部ベースライン・再学習・ファインチューニング比較）

通常ファインチューニング（対象のみ／リプレイ付き）、スクラッチ再学習、ブラックボックス残差アダプタ、および Model Semantic IR（直接ハイブリッド／Stage 1.5／Stage 2）の 6 方式を、同一の事前固定 ID・OOD 集合と連続 3 編集ストレス試験で比較しました。全 19 自動テスト通過済み、未丸め観測データは [observations_phase4c.json](observations_phase4c.json) に保存しています。

### 1. 回帰タスク（2D & 16D、各 3 seed × 2 編集 = 6 件）

| 方式 | 2D ID/OOD MAE $I$ | 16D ID/OOD MAE $I$ | 16D ID/OOD MAE $E$ | 16D 実行時間 | 追加推論パラメータ |
| --- | --- | --- | --- | --- | --- |
| `FT_target_only` | 0.1077 / 0.1632 (1/6) | 0.0757 / 0.0818 (0/6) | 0.0034 / 0.0078 | 73.3 ms | 0 |
| `FT_with_replay` | 0.0026 / 0.0054 (6/6) | 0.00037 / 0.00097 (6/6) | 0.00037 / 0.00131 | 156.1 ms | 0 |
| `Full_retrain` | 0.00066 / 0.00307 (6/6) | 0.00053 / 0.00153 (6/6) | 0.00040 / 0.00122 | 405.6 ms | 0 |
| `BlackBox_residual` | 0.00027 / 0.00214 (6/6) | 0.00014 / 0.00045 (6/6) | 0.00044 / 0.00088 | 259.5 ms | **+145** |
| **`IR_direct_hybrid`** | **`0.0 / 0.0`** (6/6) | **`0.0 / 0.0`** (6/6) | **0.00029 / 0.00038** | **3.9 ms**（勾配 0 回） | **0** |
| `IR_stage2` | 0.00012 / 0.00039 (6/6) | 0.00007 / 0.00015 (6/6) | 0.00012 / 0.00036 | 867.3 ms | 0 |

### 2. 連続 3 編集ストレス試験（2D 回帰 `B1 -> B2 -> B3`、3 seed）

| 方式 | 合格率 | 最終 $M_3$ ID 全体 MAE | $I_{\text{joint}}$ MAE | 最終 $M_3$ **OOD 全体 MAE** | 合計実行時間 |
| --- | --- | --- | --- | --- | --- |
| `FT_target_only` | 0 / 3 | 0.3249 | 0.1441 | 0.6487 | 195.5 ms |
| `FT_with_replay` | 3 / 3 | 0.00379 | 0.00658 | 0.1397 | 412.2 ms |
| **`IR_direct_hybrid`** | **3 / 3** | **0.00088** | **`0.0`** | **0.00100**（リプレイ FT の **1/140**） | **9.2 ms**（**45 倍高速**） |
| `IR_stage2` | 3 / 3 | 0.00026 | 0.00038 | 0.0526 | 2433.1 ms |

### 3. 非整列 2D Cross-Entropy 分類（3 seed × 2 編集 = 6 件：IR 直接編集が使えない条件）

| 方式 | ID 合格 | OOD 合格 | ID → OOD Efficacy | ID → OOD Locality | 平均実行時間 | 追加推論パラメータ |
| --- | --- | --- | --- | --- | --- | --- |
| `FT_target_only` | 0 / 6 | 0 / 6 | 1.000 → 0.833 | 0.736 → 0.917 | 65.3 ms | 0 |
| `FT_with_replay` | **6 / 6** | 3 / 6 | 0.998 → 0.837 | 0.988 → **0.985** | 289.4 ms | 0 |
| `Full_retrain` | **6 / 6** | 3 / 6 | 1.000 → 0.989 | 0.997 → 0.969 | 674.0 ms | 0 |
| `BlackBox_residual` | **6 / 6** | **5 / 6** | 1.000 → **0.997** | 0.998 → **0.986** | 504.8 ms | **+60** |
| **`IR_stage1_5_readout`** | **6 / 6** | 3 / 6 | 0.999 → 0.869 | 0.988 → 0.965 | **250.7 ms** | **0** |
| `IR_stage2`（全層） | **6 / 6** | **1 / 6** | 1.000 → **0.764** | 0.993 → **0.918** | **1647.4 ms** | 0 |

### Phase 4c（RQ5）で確定した優位条件と非優位条件

1. **Model Semantic IR が圧倒的に優位な条件**：重み空間に幾何学的直接編集（`Bundle Stage 1` または厳密 `mathematically_dead` 割当て）が適用できる領域では、通常リプレイ FT より **40〜50 倍高速**（スクラッチ再学習より **100 倍超高速**）、勾配評価 0 回・追加パラメータ 0 で、ID・OOD ともに不変領域漏洩 `0.0`、連続 3 編集の OOD 誤差でリプレイ FT の **1/140** という決定的な優位性を示した。
2. **Model Semantic IR が優位でない条件**：非整列な Cross-Entropy 分類器で全層最適化（`IR_stage2`）へフォールバックした場合、実行時間（`1647 ms`）でも OOD 合格率（`1/6`）でも、単純な `FT_with_replay`（`289 ms`, `3/6`）や `BlackBox_residual`（`505 ms`, `5/6`, ただし追加パラメータ +60・重み出自なし）に明確に劣った。出力層限定 `IR_stage1_5_readout` は `FT_with_replay` と互角以上（`251 ms`, OOD Eff `0.869` vs `0.837`）だが、**Model Semantic IR の本質的な価値は「直接的な構造編集・厳密 dead 割当て・事前競合警告・出自追跡」にあり、全層再最適化の代替ではない**ことが定量的に確定した。

---

## 2026-11-29 の Phase 5a 実測結果（ノイズ耐性曲線・非区分線形相関表形式タスク）

ノイズのない合成区分線形教師という前提を外し、①観測ノイズ $\sigma \in \{0.00, 0.02, 0.05, 0.10, 0.20\}$ の段階的付与（Part A）、②真の関数に厳密ヒンジが存在しない 2 種類の相関・ノイズ付き滑らか曲線表形式タスク（Part B：`curved_risk_corr_d6`, `friedman1_tabular_d6`）を実測しました。全 22 自動テスト通過済み、未丸め生値を [observations_phase5a.json](observations_phase5a.json) に保存しています。

### Part A：観測ノイズ耐性曲線（$d = 6$ 4 ヒンジ MSE、幅 16 × 3 seed × 2 編集 = 各 6 件）

| ノイズ $\sigma$ | Clean Val MAE | ブラインド Prec / Rec / FP | 実効束数 $N_{\text{eff}}$ | Bundle S1（ID/OOD・FN） | Bundle S1 平均 ID MAE $E$ / OOD MAE $I$ | Stage 1.5（ID） | FT+Replay（ID/OOD・OOD MAE $I$） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `0.00` | 0.0012 | **1.000 / 1.000 / 0.0** | 3.89 | **6/6** / **6/6**（FN=0） | `0.00081` / `2.29e-6` | 4 / 6 | 6/6 / 6/6 (`0.00198`) |
| `0.02` | 0.0021 | **1.000 / 1.000 / 0.0** | 3.91 | **6/6** / **6/6**（FN=0） | `0.00147` / `2.50e-5` | 3 / 6 | 6/6 / 6/6 (`0.00253`) |
| `0.05` | 0.0057 | **1.000 / 1.000 / 0.0** | 4.11 | **6/6** / **6/6**（FN=0） | `0.00440` / `6.82e-6` | 3 / 6 | 6/6 / 6/6 (`0.00791`) |
| `0.10` | 0.0143 | **1.000 / 1.000 / 0.0** | 4.77 | **6/6** / **6/6**（FN=0） | `0.00940` / `1.70e-4` | 3 / 6 | 6/6 / 6/6 (`0.01058`) |
| `0.20` | 0.0301 | **0.790 / 1.000 / 1.3** | **6.85** | **6/6** / **6/6**（FN=0） | `0.01636` / `7.07e-4` | 4 / 6 | 6/6 / 6/6 (`0.00763`) |

### Part B：非区分線形・相関特徴の滑らか曲線表形式タスク（$d = 6$, 幅 24, $\sigma = 0.05$, 各 3 seed）

| タスク | Clean Val MAE | 観測ユニット / 束数（圧縮比・$N_{\text{eff}}$） | 代数的自己整合性（汎用 DSL） | Bundle S1（ID・FN） | 厳密 Dead 割当て（ID/OOD） | Stage 1.5（ID / OOD・実行時間） | FT+Replay（ID / OOD・実行時間） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `curved_risk_corr_d6`（$\rho=0.6$） | 0.0153 | 24.0 / 24.0（`1.00`, `13.6`） | **3 / 3**（$I$ 漏洩 `0.0`） | **0 / 3**（**FN = 0**） | 該当なし (`0/0`) | **3/3** / 1/3（`2.6 ms`） | **3/3** / **3/3**（`173 ms`） |
| `friedman1_tabular_d6` | 0.0212 | 23.7 / 23.3（`1.02`, `10.2`） | **3 / 3**（$I$ 漏洩 `0.0`） | **0 / 3**（**FN = 0**） | **1 / 1**（$E=2.77 \times 10^{-16}$, $I=0.0$） | **3/3** / **0/3**（`2.3 ms`） | **3/3** / **2/3**（`157 ms`） |

### Phase 5a で確定した知見（ノイズ耐性と「代数的自己整合 vs 人間の意味対応」の分離）

1. **ノイズ下でも真のヒンジ構造がある限り、ブラインド発見と直接編集は $\sigma = 0.10$ まで堅牢**：$\sigma = 0.10$（信号標準偏差の約 15%）まで `Precision = 1.000, Recall = 1.000, FP = 0.0` を維持し、$\sigma = 0.20$（約 30% の強ノイズ）で初めてノイズ吸収ユニットが有意閾値を超えて偽束（`FP = 1.3`, `Precision = 0.790`, $N_{\text{eff}} = 6.85$）が発生した。全 30 編集ケースで未警告失敗は `FN = 0`、OOD $I$ 漏洩も `FT_with_replay` より 1〜2 桁小さかった。
2. **真の関数が滑らかな曲線（非区分線形）になると、束細分化（Bundle Shattering）により「モデル自身の代数的 IR 自己整合性」と「人間の意味編集」が完全に乖離する**：`curved_risk_corr_d6` と `friedman1_tabular_d6` では 24 ユニットがほぼ圧縮されず（圧縮比 `1.00〜1.02`, $N_{\text{eff}} = 10.2 \sim 13.6$）、モデル自身の束に対する汎用 DSL 編集は `6/6`（ID・OOD とも $I$ 漏洩 `0.0`）で完全整合する一方、人間の意図した単一束直接編集（Bundle Stage 1）は `0/6` で全滅し、かつ事前警告が全件を捕捉した（`TP = 6, FN = 0`）。
3. **厳密 `mathematically_dead` 割当ては教師関数が非区分線形（Friedman #1）でも成立する**：Friedman #1 学習モデルのうち 1 個だけ自然発生した厳密 dead ユニットを用いた割当ては、曲線モデルに対しても ID MAE $E = 2.77 \times 10^{-16}$・ID/OOD MAE $I = 0.0$ を達成した。
4. **曲線モデルでのフォールバック境界（Stage 1.5 vs FT+Replay）**：細分化された 24 本のスプライン基底のおかげで閉形式リッジ回帰 `Stage 1.5`（約 `2.5 ms`・勾配 0 回）は ID では `6/6` 全勝したが、OOD では打ち消し合う大きな出力重みが外挿崩壊し（`1/6`、Friedman #1 では `0/3`・OOD MAE $E = 0.105, I = 0.081$）、OOD 安全性では `FT_with_replay`（`5/6`・OOD MAE $I = 0.015 \sim 0.028$）が明確に優位となった。

---

## 2026-11-29 の Phase 5b 実測結果（滑らかな非 ReLU 活性化関数：Softplus / GELU / SiLU）

厳密な折れ曲がり境界と正スケーリング同次性を持たない滑らかな活性化関数群（`Softplus(β=20, 10, 5, 2)`・`GELU`・`SiLU`）を `ReLU` と同一条件（2D 3 ヒンジ回帰・幅 12 × 3 seed）で比較し、対称性群の縮退、非単調極値 $z^*$ を含む $\ell_1$ 区間上界、テール漏洩、および鋭さダイヤル $\gamma_{\text{alloc}} = \|w_1\|_2$ 付き $\varepsilon$-準 Dead 割当てを検証しました。全 25 自動テスト通過済み、未丸め生値を [observations_phase5b.json](observations_phase5b.json) に保存しています。

### Part A/B：7 活性化関数連続体の対称性・テール漏洩・書き戻し比較（各 3 seed）

| 活性化関数 | Val MAE | $S_H$ 一致 / $\mathbb{R}_+^*$ 破れ | 学習された鋭さ $\gamma$ | 照合束数 | Bundle S1（ID） | B1 MAE $I$ ($\epsilon = 0.04 \to 0.30$) | Stage 1.5（ID / OOD） | FT+Replay（ID / OOD） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `relu` | 0.0014 | 3/3 / **`0.000`** | 0.86 | 1 | **3 / 3** | `0.00000` → `0.00000` | 3/3 / 3/3 | 3/3 / 3/3 |
| `softplus_b20` | 0.0057 | 3/3 / `0.039` | 1.30 | 1 | **3 / 3** | `0.00065` → `0.00000` | 3/3 / 3/3 | 3/3 / 3/3 |
| `softplus_b10` | 0.0105 | 3/3 / `0.068` | 1.55 | 1 | **3 / 3** | `0.00320` → `0.00007` | 3/3 / 3/3 | 3/3 / 3/3 |
| `softplus_b5` | 0.0174 | 3/3 / `0.153` | 2.03 | 1 | **3 / 3** | `0.00933` → `0.00090` | 3/3 / 3/3 | 3/3 / 3/3 |
| `softplus_b2` | 0.0322 | 3/3 / `0.527` | 2.52 | 1 | **3 / 3** | `0.02714` → `0.00956` | 3/3 / 0/3 | 3/3 / 0/3 |
| **`gelu`** | 0.0246 | 3/3 / `0.205` | 2.21 | **2（対形成）** | **0 / 3** | **`0.06450` → `0.06458`** | 3/3 / 1/3 | 3/3 / 0/3 |
| **`silu`** | 0.0355 | 3/3 / `0.284` | 2.54 | **2（対形成）** | **0 / 3** | **`0.11876` → `0.13115`** | 3/3 / 0/3 | 3/3 / 3/3 |

全 21 モデル・全ユニットで $\ell_1$ 区間上界（GELU の $z^* = -0.7518$・SiLU の $z^* = -1.2785$ を含む）の違反は **0 件**でした。

### Part C：鋭さダイヤル $\gamma_{\text{alloc}}$ 付き $\varepsilon$-準 Dead 割当て（$\epsilon = 0.04$、全 18 点で解析上界健全 `sound=True`）

| 活性化関数 | $\gamma = 1.0$（MAE $I$ / Max $I$ / 上界） | $\gamma = 5.0$ | $\gamma = 10.0$ | $\gamma = 25.0$ | $\gamma = 50.0$（ID/OOD 合格） |
| --- | --- | --- | --- | --- | --- |
| `softplus_b2` | `2.19e-1` / `4.90e-1` / `4.91e-1` (Fail) | `7.15e-3` (Pass) | `1.26e-3` (Pass) | `6.77e-5` (Pass) | **`2.34e-6`** / `2.65e-4` / `2.72e-4` (**Pass**) |
| `gelu` | `2.07e-1` / `2.55e-1` / `2.55e-1` (Fail) | `1.20e-2` (Pass) | `2.62e-3` (Pass) | `2.51e-4` (Pass) | **`1.01e-5`** / `1.33e-3` / `1.37e-3` (**Pass**) |
| `silu` | `2.92e-1` / `4.17e-1` / `4.17e-1` (Fail) | `4.13e-2` (Fail) | `9.81e-3` (Pass) | `1.27e-3` (Pass) | **`1.97e-4`** / `7.11e-3` / `7.16e-3` (**Pass**) |

### Phase 5b で観測された傾向と崩壊メカニズム

1. **対称性群の縮退と鋭さパラメータ化**：滑らかな活性化関数では $\mathbb{R}_+^*$ 正スケーリング対称性が厳密に破れ（最大出力差 `0.039〜0.527`）、$S_H$ 置換対称性のみが残る（ただし他種の等価表現や複数ユニット相殺の不存在を意味するものではない）。一方 $\|w_1\|_2 = \gamma$ は遷移幅の鋭さを支配する物理量になり、勾配法自身も滑らかな関数ほど $\gamma$ を自発的に引き上げて（`0.86 → 2.54`）ヒンジへ近づける傾向を示した。
2. **凸単調（Softplus）と非単調（GELU / SiLU）の断絶**：凸単調な `Softplus` は $\beta = 2$ まで単一束パッチが `3/3` 成立し、境界マージン $\epsilon = 0.04 \to 0.30$ でテール漏洩が指数的に減衰した。対照的に、負のくぼみ（negative lobe）を持つ `GELU`・`SiLU` では、学習器が負のくぼみを打ち消すために**同一法線上に 2 本のシフト対（`matched_count = 2`）を自発的に形成**し、単純な直接パッチが相殺バランスを壊して **`0/3` へ崩壊**（マージンを `0.30` へ広げても漏洩が減らず逆に増加）した。
3. **負のくぼみを $I$ 外へ追い出す幾何的臨界点 $\gamma_{\text{crit}}(\epsilon) = |z^*| / \epsilon$ と $\varepsilon$-準 Dead 割当て**：非単調極値 $z^*$ を組み込んだ ID 解析上界は全 18 点で実測 `max_I` と 3〜4 桁精度で一致した（なお、当初 65 点格子を使っていた正側 `sup_linear_gap_on_interval` は監査で厳密解析式へ修正済み）。$\gamma_{\text{alloc}} > |z^*| / \epsilon$ は負のくぼみを $I$ から $B$ へ追い出す幾何条件であり、編集合格の必要十分条件ではない。高 $\gamma_{\text{alloc}}$ により手組みモデル（Part C）と自然学習モデル（Control 2）の双方で ID/OOD 合格・漏洩低減を確認した一方、自然学習モデルでは元ユニットの残留寄与が下限床となり、高 $\gamma$ に伴う重みノルム増大とのトレードオフがある。

---

## 2026-11-29 の Phase 5c 実測結果（深さ $L = 1, 2, 3, 4$ 合成構造と深層 Dead チャンネル鎖）

任意深さ $L$ 層の ReLU MLP（幅 8 × $L = 1, 2, 3, 4$ × 2 タスク × 3 seed = 24 モデル）に対し、全層対称性正規化、層別区間境界伝播（IBP）による Dead 認証と経験的未発火のギャップ、独立 $L$ 層領域テーブルの未観測領域率、および深層書き戻し 4 方式を比較しました。全 27 自動テスト通過済み、未丸め生値を [observations_phase5c.json](observations_phase5c.json) に保存しています。

### 深さ $L = 1 \to 4$ スケーリング実測表（各 3 seed、4,096 点プローブ・3,000 点評価）

| タスク・深さ $L$ | Val MAE | 対称性最大差 | 観測領域数 / 未観測率 | IBP Dead / 経験未発火（Gap） | 自然 Dead 鎖（ID/OOD） | 予約 Dead 鎖（ID/OOD・OOD $I$） | 最終層 Readout（ID / OOD） | FT+Replay（ID / OOD・OOD $E$） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `additive` $L=1$ | 0.0022 | `4e-16` | 21.7 / `0.02%` | 1 / 1 (`0`) | **1/1** / **1/1** | **3/3** / **3/3** (`0.0`) | **3/3** / **3/3** | **3/3** / **3/3** (`0.0075`) |
| `additive` $L=2$ | 0.0015 | `9e-16` | 33.3 / `0.06%` | 1 / 2 (`1`) | 0/0 | **3/3** / **3/3** (`0.0`) | 2/3 / 1/3 | 3/3 / 2/3 (`0.0353`) |
| `additive` $L=3$ | 0.0028 | `9e-16` | 59.0 / `0.14%` | 8 / 11 (`3`) | **1/1** / **1/1** | **3/3** / **3/3** (`0.0`) | 1/3 / **0/3** | 3/3 / 1/3 (`0.0639`) |
| `additive` $L=4$ | 0.0030 | `1.3e-15` | 41.3 / `0.04%` | 20 / 21 (`1`) | **2/2** / **2/2** | **3/3** / **3/3** (`0.0`) | **0/3** / **0/3** | 3/3 / **0/3** (`0.1502`) |
| `and_xor` $L=1$ | 0.0463 | `1.3e-15` | 25.0 / `0.04%` | 0 / 0 (`0`) | 0/0 | **3/3** / **3/3** (`0.0`) | 1/3 / 1/3 | 3/3 / 0/3 (`0.1023`) |
| `and_xor` $L=2$ | 0.0038 | `7e-16` | 70.0 / `0.16%` | 0 / 0 (`0`) | 0/0 | **3/3** / **3/3** (`0.0`) | **0/3** / **0/3** | 3/3 / 2/3 (`0.0472`) |
| `and_xor` $L=3$ | 0.0032 | `1.1e-15` | 101.0 / `0.23%` | 2 / 3 (`1`) | 0/0 | **3/3** / **3/3** (`0.0`) | **0/3** / **0/3** | 3/3 / 1/3 (`0.0794`) |
| `and_xor` $L=4$ | 0.0025 | `8e-16` | 100.3 / **`0.34%`** | 7 / 9 (`2`) | **1/1** / **1/1** | **3/3** / **3/3** (`0.0`) | **0/3** / **0/3** | 3/3 / 1/3 (`0.0633`) |

全 24 モデルで IBP 境界違反は **0 件**、$L$ 層対称性正規化差はすべて機械精度内（$\le 1.3 \times 10^{-15}$）でした。

### Phase 5c で観測された深さスケーリングの傾向と境界

1. **深さが増すと最終層 Readout 限定編集もリプレイ FT（OOD）も同時に崩れる**：
   - `Readout-Only`（最終層リッジ回帰）は、`additive` で ID 合格率が **`3/3 → 2/3 → 1/3 → 0/3`**（$L=4$ で ID MAE $E = 0.171$）へ急落し、`and_xor` では $L \ge 2$ で ID・OOD とも **`0/3`** となった。深層で特徴がタスク固有表現へ折り畳まれるため、最終層だけでは入力空間の局所ヒンジを張れなくなる。
   - `FT_with_replay` は ID では全深さ `3/3` を保ったが、OOD では多層乗算による外挿ドリフトが増幅され、`additive` の OOD 合格率が **`3/3 → 2/3 → 1/3 → 0/3`**（OOD MAE $E: 0.0075 \to 0.1502$）へ崩壊した。
2. **IBP 認証済み深層孤立 Dead チャンネル鎖（$d_1 \to \dots \to d_L \to \text{out}$）の成立範囲と OOD 注意点**：
   - **自然 Dead 鎖（`5/5`）**：全層に ID-IBP 認証済み dead ユニットが揃った `5/5` 件すべてで **ID 不変集合漏洩は厳密 `0.0`**、OOD も `5/5` 合格だった。ただし監査で、うち **2/5 件（`L=1 s5501`: `2.74e-5`, `L=3 s5502`: `1.99e-3`）は ID-dead ユニットが OOD で目覚めたことによる非ゼロ漏洩**を含むことを確認した（`R=2.0` IBP 認証で事前回避可能）。
   - **予約 Dead 鎖（`ResChain`: 学習後追加 `24/24`＋学習時凍結確保 Control 3）**：事前の予約容量オーバーヘッド（例：$L=4$, 基本幅 8→9 で基本 `249`＋予約 `+58` パラメータ、編集時追加 `0`）を支払う代わりに、代数的恒等式として任意の有限深さ $L$ で成立し、$L = 1..4$ の実測でも ID・OOD とも漏洩厳密 `0.0`・勾配 0 回を確認した。

> **批判的再点検・追加対照実験・人間向けガイド**：Phase 1〜5c の再点検と 3 件の追加対照実験（[observations_audit_controls.json](observations_audit_controls.json)）は [docs/guide/01-audit-and-corrections.ja.md](../../docs/guide/01-audit-and-corrections.ja.md)、人間向けの体系的なガイド入口は [docs/guide/README.ja.md](../../docs/guide/README.ja.md) にまとめています。










