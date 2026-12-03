# ニューラルネットワーク内部意味差分テストとモデル意味論形式検証
### — Neural Linker を「標準試料生成装置」とする Model Semantic IR 研究計画書 & 既存実装棚卸し —

- **正式テーマ名**: ニューラルネットワーク内部意味差分テストとモデル意味論形式検証（*Neural Internal Semantic Differential Testing & Model Semantic Formal Verification*）
- **対象プロジェクト**: Nerune（ネルネ：Model Semantic IR / Bidirectional Neural HLS / Neural Linker / NABI・ANI）および Cerune（セルーン）エコシステム
- **関連文書**: [NABI & ANI 正式仕様書](nabi-ani-specification.ja.md) / [88.7M モデル解剖・実証レポート](nobunaga-89m-model-forensics-and-linking.ja.md) / [Semantics 階層・双方向性分類](semantics-and-bidirectionality-taxonomy.ja.md) / [Phase 1〜8b 成果総括](research-summary-phase1-to-8b.ja.md) / [独立 Lean 4 形式検証](../experiments/formal_verification/README.md)

> [!NOTE]
> 本ドキュメントは、**Neural Linker（NABI）を「既知の意味・構造を持つ人工回路（標準試料：Standard Specimen）を自然学習済みモデルの内部へ非破壊配置する実験装置」**として転用し、
> 1. **ニューラルネットワーク内部意味差分テスト（Neural Internal Semantic Differential Testing）**: 同一モデル内での 3 群対照（Base / Linked / Disabled）・人工標準試料 vs 自然学習回路・異構造等価バリアント vs 無機能デコイの内部意味差分による解析器校正と不変量発見
> 2. **モデル意味論形式検証（Model Semantic Formal Verification）**: 抽出・合成された両者の意味構造を共通 S0 / S1 / S2 IR（厳密契約＋近似 IIA 契約）および Lean 4 形式検証・機械検査反例へ接続し、成立条件と限界を形式的に確定する検証体系
>
> の 2 本柱を反証可能な仮説と段階的実験計画として定式化した設計書である。

---

## 1. 研究の核心アイデアと問題設定

### 1.1 従来の Mechanistic Interpretability（MI）が抱えるジレンマ
自然学習済みモデルの意味構造を解明する研究には、長らく以下の二分法（Validation Gap）が存在する：

1. **自然モデルの事後解析（Post-hoc MI）**: 実際の学習済みモデル（GPT-2 / Llama / Gemma 等）を解析できるが、**真の正解回路（Ground Truth）が未知**であるため、抽出された回路や特徴が本物か「もっともらしい物語（storytelling）」かを検証しにくい。
2. **完全合成モデル（Tracr 等）**: RASP プログラムから重みを決定論コンパイルするため正解回路は厳密に既知だが、**モデル全体が人工構成であり、自然学習モデル特有の密な重ね合わせ（Superposition）・LayerNorm 結合・統計的重み分布と乖離**している。

### 1.2 本研究の転回：In-Situ Standard Specimen（同一モデル内・既知標準試料）
Nerune はもともと「未知の学習済みモデルから意味的構造を発見する（Model Semantic IR）」研究から出発し、その過程で既存重みを破壊せずに構造・状態機械を埋め込める **Neural Linker（NABI）** に到達した。

本研究はこの道具を逆転させ、**「同一の自然学習済み Transformer の残差ストリーム・重み空間の中に、意味と構造が既知の多様な人工回路（標準試料）を制御可能に共存させる」**ことで、以下を同時に狙う：

- **解析手法の校正（Calibration）**: 正解付きの人工標準試料に対するブラインド解析で、抽出器が「本当の意味」を拾っているのか「リンカの癖（コンパイラ指紋）」を拾っているだけなのかを厳密に検定する。
- **同機能対照（Controlled Side-by-Side Comparison）**: 同一モデル内で、同じ機能（例：連想検索、状態保持、条件分岐）を担う「自然学習回路」と「人工合成回路」を並置し、構造・部分空間・因果挙動の差と共通不変量を測る。
- **仮説転移と共通 IR 記述**: 人工試料から得た意味論の仮説・診断法を未知の自然学習回路へ適用し、因果介入で反証テストした上で、両者を共通の **S0 / S1 / S2 IR** でどこまで記述できるか（またどこで破綻するか）を確定する。

```mermaid
flowchart LR
    subgraph SPEC["1. 既知標準試料の生成 (Neural Linker / NABI)"]
        S_FUNC["多様な意味プリミティブ<br/>(情報伝達 / 状態保持 / 条件分岐 / 合成DAG)"]
        S_VAR["異構造等価実装<br/>(直列 / 並列 / 回転・重ね合わせ / 微調整ドリフト)"]
        S_DEC["無機能デコイ回路<br/>(指紋トラップ)"]
    end

    subgraph MODEL["2. 同一モデル内での 3 群対照実験"]
        M_BASE["Base Model<br/>(自然学習のみ)"]
        M_LINK["Linked Model<br/>(自然回路 + 人工標準試料)"]
        M_ABL["Disabled / Unlinked Model<br/>(無効化・摘出対照)"]
    end

    subgraph AUDIT["3. ブラインド解析 & 反証検定"]
        A_EXT["解析器群<br/>(RW-PCA / DAS / Patching / SAE)"]
        A_INV["実装非依存の意味的不変量抽出"]
        A_TR["自然学習回路への因果介入転移"]
    end

    subgraph IR["4. 共通 3-Tier IR 記述と限界確定"]
        IR_OUT["S0 (実行) / S1 (幾何・通信) / S2 (因果抽象 + IIA信頼度)"]
    end

    S_FUNC --> M_LINK
    S_VAR --> M_LINK
    S_DEC --> M_LINK
    M_BASE <--> M_LINK
    M_LINK <--> M_ABL
    M_LINK --> A_EXT --> A_INV --> A_TR --> IR_OUT
```

---

## 2. 先行研究との関係と厳密な位置づけ

過剰主張を避けるため、既存の主要研究が「すでに解決していること」と「本研究が補完・差別化できる点」を明確に切り分ける。

| 先行研究 | 代表論文・手法 | 強み | 限界・未解決点 | 本研究（Nerune）との関係・差分 |
|---|---|---|---|---|
| **Tracr / RASP** | Lindner et al. (2023), Weiss et al. (2021), TracrBench (2024) | プログラムから厳密な正解回路を重みへコンパイルできる実験室。 | モデル全体が人工重みで、自然言語学習モデル特有の密分布・多義性・自然回路との共存がない。 | 人工コンパイルの発想を継承しつつ、**自然学習済みモデルの内部へ非破壊共存**させる点が異なる。 |
| **Transformer Programs** | Friedman et al. (NeurIPS 2023) | 解釈可能な制約付き構造で学習し、Python コードへ自動逆コンパイル可能。 | 特殊な離散・分離アーキテクチャを前提とし、標準 Transformer の既学習モデルには直接使えない。 | 本研究は**標準 Pre-Norm Causal Transformer** の無改変ベース重みを対象とする。 |
| **InterpBench (SIIT)** | Gupta et al. (NeurIPS 2024) | **最も近い先行研究。** Strict Interchange Intervention Training により、既知の因果回路を勾配学習で埋め込んだ「半合成（Semi-Synthetic）モデル」を構築。 | 勾配学習でモデル全体（または対象タスク）を作り直す必要があり、既存 LLM への非破壊な着脱・3群対照や同一モデル内での多機能並置は困難。一方、**重み分布の自然さでは SIIT が NABI より優れる**。 | **相補的関係。** NABI は厳密な着脱・3群対照・角度制御（直交→重ね合わせ）が強みだが、素の NABI は不自然に綺麗すぎる弱点を持つ。本研究では「NABI + 回転/重ね合わせ + 軽微な微調整ドリフト」で SIIT の利点も取り込む。 |
| **MIB / RAVEL** | Mueller et al. (2025), Huang et al. (ACL 2024) | 回路局在（Attribution Patching 等）と因果変数局在（DAS / SAE）の標準ベンチマーク。MIB は「教師あり DAS が強く、無教師 SAE は単純ニューロンに必ずしも勝てない」等の知見を提示。 | 評価対象は自然モデルの既知タスク（IOI・算術・属性分離等）に限られ、任意の構造バリアントや実装非依存不変量の制御実験は難しい。 | **競合ではなく接続先。** MIB/RAVEL の評価プロトコル（因果介入・IIA）を、Nerune のブラインド標準試料スイートに適用して解析器をストレス検証する。 |
| **Causal Scrubbing / DAS / Circuit Tracing** | Chan et al. (2022), Geiger et al. (2024), Anthropic (2025) | 因果抽象（IIA）・直交部分空間探索（DAS）・Cross-Layer Transcoder による帰属グラフ抽出。 | 抽出グラフの「真偽」や「別の等価実装との対応」を独立検定する正解基準が不足。 | Nerune は Phase 9a/9b/11e で DAS を既に実装済み。これらを**解析器側**として用い、人工標準試料で校正したうえで自然回路へ転移させる。 |
| **Communication Map / Talking Heads** | Elhage et al. (2021), Merullo et al. (2024), Wang (2026) | 重み行列のみから層間ヘッド結合・低ランク通信チャネル（RW-PCA）を抽出。 | 静的結合（重み上つながっている）と動的因果機能（実際に使われている）の分離が課題。 | `nabi_comm_map.py` として実装済み。本研究では「静的結合はあるが無機能なデコイ回路」を用いてその限界を直接テストする。 |

> [!IMPORTANT]
> **正直な自己評価（過大評価の防止）**:
> 現在の NABI 人工回路は「追加デッド FFN レーン + 追加 Attention ヘッド + 既存と直交する $G_{\text{NABI}}$ 空きレジスタ空間」に配置されるため、**そのままでは InterpBench（SIIT）よりも重み空間上“人工的すぎて見分けやすい”**。この弱点を放置してブラインド解析に成功しても「リンカ指紋を見つけただけ」で科学的価値はゼロになる。したがって **「実装の多様化・回転・重ね合わせ・デコイ混入・軽微なドリフト」を計画の中核に据えることが不可欠**である。

---

## 3. 既存 Nerune 実装の棚卸し（事実ベース）

リポジトリ内の既存コード・検証基盤を「そのまま使える資産」と「未実装・制約」に分けて棚卸しする。

### 3.1 既に実装済み・検証済みの資産

| カテゴリ | 実ファイル | 現在の到達点（実測・証明済みの範囲） | 本研究での使い道 |
|---|---|---|---|
| **3-Tier IR & 双方向コンパイラ** | [`hir_to_ir.rs`](../experiments/bidirectional_compiler/src/hir_to_ir.rs), [`ir_to_nn.rs`](../experiments/bidirectional_compiler/src/ir_to_nn.rs), [`nn_to_ir.rs`](../experiments/bidirectional_compiler/src/nn_to_ir.rs), [`neural_linker.rs`](../experiments/bidirectional_compiler/src/neural_linker.rs) | Cerune（セルーン） ⇔ S2 (`.arir`) ⇔ S1 (`.ciir`) ⇔ S0 (`.opir`) の往復（誤差 $\le 10^{-12}$）、T67 $L_1$-Farkas 衝突禁止リンク。 | 共通 S0/S1/S2 IR スキーマの設計土台、小規模 MLP 層での厳密検証。 |
| **NABI/ANI 89M 静的リンカ & 状態機械** | [`nerune_bundle_cli.py`](../experiments/model_semantic_ir/nerune_bundle_cli.py), [nabi-ani-specification.ja.md](nabi-ani-specification.ja.md) | 88.7M 12層モデルに対し無改変ベース重み上へ `link-skill` / `link-phrase` / `link-pipeline` / `link-manifest`、**BOS-Sink Latch / SR-Latch / BOS-Clock Recency**、および可逆な **`unlink-*`** を実装済み。100スキル規模で交差発火 0/9,900、全ステップ非リンク誤発火 0 を実証。 | **3群対照（Base / Linked / Unlinked）の即席生成装置**、状態保持系・条件系標準試料の埋め込み基盤。 |
| **重み幾何・Communication Map 解析** | [`nabi_comm_map.py`](../experiments/model_semantic_ir/nabi_comm_map.py) | 全ヘッド対の Q/K/V 結合マトリクス、SVD 低ランク解析、RW-PCA（使用中レジスタ抽出）、$G_{\text{NABI}}$ 空きレジスタ（768中581次元）、ライブ部分空間アブレーション（Induction & PPL）。 | 人工回路 vs 自然回路の重み幾何・部分空間比較、および解析器のベースライン。 |
| **非リンク全ステップ監査・CE12 監査** | [`audit_unlinked_stress.py`](../experiments/model_semantic_ir/audit_unlinked_stress.py), `nerune_bundle_cli.py audit` | 全デコードステップ・全監視レーンの誤発火カウント、PPL 比較、Hard Negatives 監査、未見エンティティでの暗記ショートカット（CE12）監査。 | 3群対照における副作用・ドリフト計測、偽陽性チェック。 |
| **因果抽象 & DAS（自然学習回路の解読）** | [`phase9a_causal_abstraction.py`](../experiments/model_semantic_ir/phase9a_causal_abstraction.py), [`phase9b_das_subspace_abstraction.py`](../experiments/model_semantic_ir/phase9b_das_subspace_abstraction.py), [`phase11e_text_semantic_extraction.py`](../experiments/model_semantic_ir/phase11e_text_semantic_extraction.py) | 2層 Causal LM（ランダム初期値学習）で Induction Head の役割発見、相関 Linear Probe と因果 DAS（Stiefel 多様体上の直交部分空間介入）の分離実証（汎化モデル IIA `98.4%` vs 暗記モデル CE12 棄却）。 | **小型モデルでの人工 vs 自然の精密比較実験室**、および 89M への DAS 拡張の原型。 |
| **Lean 4 形式検証 & 機械検査反例** | [`experiments/formal_verification/`](../experiments/formal_verification/README.md), [semantics-and-bidirectionality-taxonomy.ja.md](semantics-and-bidirectionality-taxonomy.ja.md) | 76 普遍定理（T1〜T72）+ 12 機械検査反例（CE1〜CE12）= 88/88 clean。特に **CE4/CE5/CE10（LayerNorm 結合）**、**CE11（中間層編集の未来波及）**、**CE12（暗記とアルゴリズムの非識別性）** が形式化済み。 | 「数学的に越えられない壁」と「手法で突破すべき境界」の判定基準。 |
| **可視化 & ライブ診断ツール** | [`tools/nerune_studio/`](../tools/nerune_studio/src/main.rs), [`nerune_chat_ui.py`](../experiments/model_semantic_ir/nerune_chat_ui.py) | Pure Rust の 3-Tier IR IDE、T67 Neural Linker、12層 NABI 回路マップ、ライブ X-Ray（BOS/SET/RESET 注意重み・発火レーン監視）。 | 実験結果のインタラクティブ検査・デバッグ環境。 |

### 3.2 現在の明確な限界・未実装ギャップ（着手前に直視すべき点）

1. **回路プリミティブの偏り（QA・トリガ偏重）**:
   - 現行の 89M `nerune_bundle_cli.py` がリンクできるのは主に「文脈/トークン一致検出 → 持続/SR/Recency ラッチ → 固定トークン列出力」であり、**任意トークンの動的コピー（人工 Induction Head）**、**複合論理分岐（AND / XOR / 優先度上書き）**、**3段以上の分岐合流 DAG** を宣言的に合成する汎用回路ジェネレータはまだ無い。
2. **「異構造等価実装」と「重ね合わせ難易度ダイヤル」の欠如**:
   - 現状のリンカは常に単一の標準形式（$G_{\text{NABI}}$ 最小固有基底への厳密直交配置 + 固定スケール）で書き込む。ブラインド解析の妥当性を保証するための **ランダム直交回転・分散符号化・並列冗長化・意図的部分干渉（角度 $\theta$ 制御）・微調整ドリフト（NABI+Drift）** が未実装。
3. **89M スケールでの DAS / Attribution Patching / 逆向き勾配ツールの不足**:
   - 現在の `FastF32CausalLM`（`nerune_bundle_cli.py`）は高速推論（forward）専用であり、89M モデルに対する **勾配ベースの DAS（直交回転部分空間学習）や Attribution Patching（backward）** を行うには PyTorch 連携または勾配計算フックが必要。
4. **S0/S1/S2 の多層・自然回路統一スキーマの未完成（`OPEN-5`）**:
   - `S1`（`.ciir`）は現状 1 層 CPWL MLP の超平面束と単層 QK/OV 回路に限定されており、多層 Transformer 内の「確率的・近似的・分散的な自然回路」を同じ IR 形式で表現する拡張仕様（近似度・IIA・残差寄与率を含むスキーマ）が未定義。
5. **LayerNorm 結合と発火時ドリフトの未定量化**:
   - 非リンク入力（非発火時）の PPL 変化は極めて小さい（`21.2899 → 21.2901`）が、**「人工回路が発火している最中」に Pre-Norm LayerNorm の標準偏差変化を通じて自然回路の挙動がどれだけ歪むか（CE4/CE5/CE10 の実機定量）** はまだ体系計測されていない。

---

## 4. 反証可能な研究仮説（H1〜H6）と棄却条件

各仮説に対し、**検証指標**と**棄却（反証）条件**を事前に固定する（成功例だけ拾う確証バイアスを構造的に排除するため）。

### H1：3群対照における共存分離性（実験装置としての妥当性）
- **仮説**: Base モデル $M_0$、人工回路をリンクした $M_{\text{link}}$、リンクを無効化した $M_{\text{off}}$（`unlink` による重み除去、およびランタイム 0 マスク）を比較したとき、非発火入力における自然回路の内部状態（層別残差コサイン類似度・LayerNorm 標準偏差変化 $\Delta\sigma/\sigma$・自然 Induction 精度・PPL）は $M_0$ と実質一致し、発火時であっても LayerNorm 結合による自然回路への副作用は入力振幅に対して定量的に予測・制御可能である。
- **検証指標**: 非発火時 $\|\Delta h_\ell\|_2 / \|h_\ell\|_2$、$\Delta\sigma_\ell / \sigma_\ell$、自然タスク精度差、発火時の非ターゲットトークン KL ダイバージェンス。
- **反証（棄却）条件**:
  - 人工回路数 $K$ を増やしたとき、非発火時であってもベースモデルの自然回路（Induction や既学習知識）の内部表現・注意パターンが有意に劣化する、または発火時の LayerNorm 結合（CE4/CE5/CE10）により自然回路の挙動が制御不能に崩壊する場合、**「同一モデル内での対照実験装置」としての前提自体が制約を受ける（有効な回路数・振幅の上限を反例として確定）**。

### H2：リンカ指紋 vs 真の意味抽出（敵対的ブラインド検定）
- **仮説**: スキル名・レーン番号・追加ヘッド番号を完全に秘匿し、かつ **(a) 無機能デコイ回路（同等の重みノルム・静的結合を持つが発火しない/出力相殺するダミー）** と **(b) 表現変換された人工回路（残差空間回転・分散符号化・重み正規化）** を混在させたブラインド設定において、「真の意味抽出器（因果介入・DAS・Attribution Patching）」は機能回路とデコイを分離できるが、「重み統計・静的結合のみに依存する手法」はリンカ指紋に騙される。
- **検証指標**: 機能回路 vs デコイの検出 AUROC / F1、ラベル非公開下での「入力条件・状態遷移・出力作用」の復元精度（因果 IIA）。
- **反証（棄却）条件**:
  - 解析器が「標準 NABI 回路では高スコア（例：F1 > 0.9）」なのに、「重み正規化／回転バリアント」で急落（例：F1 < 0.5）したり「無機能デコイ」を大量誤検出（FPR > 0.2）する場合、その解析器は**意味ではなくリンカ指紋を検出していたと反証**される。

### H3：実装非依存の意味的不変量の存在と境界
- **仮説**: 同一の意味仕様 $S^*$（例：条件付き状態切替、2要素 AND ゲート、文脈内キー・値コピー）を、構造の異なる複数の人工回路 $C_1, C_2, C_3$（例：直列 2 層型 / 並列冗長シャード型 / 残差回転＋軽微微調整型）として同一モデルへ実装したとき、**生重み・単一ニューロン活性・特定ヘッド結合などの「実装依存量」は一致しないが、因果介入構造（状態変数間の部分空間 IIA・入出力反事実テーブル・有効情報伝達ランク）は実装を超えて不変量として保存される**。
- **検証指標**: 等価回路ペア $(C_i, C_j)$ 間の距離 vs 非等価回路ペア $(C_i, C_{\text{other}})$ 間の距離の分離度（Silhouette / AUROC）を、表現レベル別（生重み / 活性化 CCA / 通信ランク / DAS 部分空間 IIA / 因果グラフ同型度）に比較。
- **反証（棄却）条件**:
  - いかなる提案不変量も「同一機能・異構造ペア」を「異機能・同構造ペア」より近く配置できない場合、その量は**意味的不変量ではなく構造特徴量に過ぎない**と棄却される。

### H4：同一機能における人工回路 vs 自然学習回路の構造対照
- **仮説**: 自然学習モデルが既に獲得している機能（まず **Induction / 連想コピー** と **前トークン参照**、次に **条件付き連想/文脈切替**）と、同一機能を解く人工標準試料を同一モデル内で比較すると、(1) 因果抽象レベル（どの層・どの時点のどの部分空間にキー/値/状態が存在するか）には共通構造が現れる一方、(2) 実装幾何レベルでは自然回路は**多義的重ね合わせ・冗長性（Backup/Hydra 効果）・斜交部分空間**を持ち、素の NABI 回路（直交・最小・単一故障点）とは明確な構造差を示す。さらに、人工回路に「既存使用中空間との意図的干渉角 $\theta$（$90^\circ \to 30^\circ$）」および「並列冗長化」を導入することで、両者のギャップを連続的に補間・定量化できる。
- **検証指標**: 有効通信ランク、部分空間主角度、単一ヘッドアブレーション耐性（Hydra 補完率）、DAS 必要ランク $r$、重ね合わせ角 $\theta$ に対する抽出精度低下曲線。
- **反証（棄却）条件**:
  - 人工回路をどれだけ重ね合わせ・冗長化しても自然回路の抽出難易度（あるいはアブレーション挙動）を再現できない場合、自然回路には**NABI 型モジュラー構成では捕捉できない本質的な大域分散計算**が存在するという重要な限界（反例）が特定される。

### H5：人工標準試料から自然学習回路への意味論仮説の因果転移
- **仮説**: 人工標準試料（H2/H3 のブラインド検定を通過した解析・介入テンプレートのみを使用）から導いた意味構造の診断仮説（例：「状態保持ヘッドの BOS-Sink/Recency 指標」「キー・値直交分離の DAS 探索手順」「条件ゲート抑制レーンの検出則」）を、**未解析の自然学習回路（ベースモデル）**へ適用すると、相関プローブだけが高い偽陽性（CE12）を排除しつつ、反事実的因果介入（Interchange Intervention）で自然回路の動作を制御・予測できる。
- **検証指標**: 未知自然回路候補に対する反事実介入成功率（IIA）と、同ランクのランダム部分空間・相関最良プローブに対する統計的有意差。
- **反証（棄却）条件**:
  - 人工試料で校正した診断仮説を自然回路へ当てたとき、因果介入 IIA がランダム部分空間または単純線形プローブを上回らない場合、「人工試料由来の意味論仮説は自然学習回路へ転移しない」と反証される。

### H6：共通 S0 / S1 / S2 IR による統一記述可能性と記述限界
- **仮説**: 人工合成回路と自然学習回路は、共通の 3 階層 IR（**S0**: 実行計算グラフ、**S1**: 通信部分空間・制約付き回路グラフ、**S2**: 高レベル因果変数・遷移規則）で統一記述できるが、**自然学習回路を S2 で記述するには「厳密等価（$\varepsilon = 0, \text{IIA} = 1$）」ではなく「確率的・近似的契約（適用ドメイン $D$、因果一致率 $\text{IIA} \in [0, 1]$、未説明残差率 $\rho$）」を IR の第一級フィールドとして組み込む必要がある**。
- **検証指標**: 人工回路と自然回路の双方を同一スキーマでシリアライズした際の、(a) 順方向予測一致率、(b) 反事実介入一致率（IIA）、(c) 記述長（MDL）対忠実度トレードオフ。
- **反証（棄却）条件**:
  - 自然学習回路の主要挙動を S1/S2 に落としたとき、意味のある圧縮（モデル本体より十分小さい記述長）を保ったまま実用的な IIA（例：ベースライン超えかつ再現可能）を達成できない場合、現行 S1/S2 抽象語彙の表現力不足が確定する。

---

## 5. 標準試料の設計原則（QA 偏重・循環論法の回避）

単純な QA スキル（トリガ文字列 → 固定回答）を 1000 個増やしても、解析器は「NABI のトリガ検出器パターン」を覚えるだけになる。これを防ぐため、標準試料は **「意味カテゴリ × 実装バリアント × 対照デコイ」の 3 軸マトリクス**で設計する。

### 軸 1：多様な意味プリミティブ（4 カテゴリ）
| カテゴリ | 具体的タスク例 | 検証したい意味構造 | 対応する自然学習回路の候補 |
|---|---|---|---|
| **1. 情報伝達（Routing / Copying）** | 文脈内キー・値コピー（人工 Induction Head）、指定オフセット参照 | Attention QK 一致による動的スロット選択と OV 値輸送 | 自然 Induction Head（89M の `L3H6 → L4H4/H8` 等） |
| **2. 状態保持（State Machine）** | 持続ラッチ（BOS-Sink）、トグル/上書き（SR-Latch / Recency）、2〜3 状態カウンタ | トークン時刻を跨ぐ持続レジスタと上書き・リセット遷移 | 文脈モード維持（敬語/口調、話題継続、括弧ネスト） |
| **3. 条件分岐（Conditional Gating）** | 論理 AND（`A ∧ B`）、否定付き条件（`A ∧ ¬B`）、優先度付き `if-elif-else` | 活性ゲートによる排他的ルーティングと Hard Negative 抑制 | 否定処理、多義語の意味曖昧性解消 |
| **4. 回路合成（Compositional DAG）** | `検出(L_a) → 状態更新(L_b) → 条件判定(L_c) → 出力合成(L_d)` の多段・分岐合流 | 複数モジュールの残差バス経由の合成と層間インターフェース | 多段推論・属性検索＋フォーマット変換 |

### 軸 2：同一機能の異構造実装バリアント（実装非依存性の検証用）
各プリミティブに対し、**入出力と因果仕様は同一だが内部実装が異なるバリアント**を用意する：
- **V1（Canonical NABI）**: 標準の $G_{\text{NABI}}$ 空きレジスタ・最小直列配置（最も綺麗な基準点）。
- **V2（Parallel / Redundant Sharded）**: 複数ヘッド・複数 FFN レーンに分散させた冗長実装（自然回路の Hydra / Backup 特性を模倣）。
- **V3（Rotated & Partially Superposed, 干渉角 $\theta$）**: ランダム直交回転および既存使用中空間との意図的干渉角 $\theta \in \{90^\circ, 60^\circ, 45^\circ\}$ で配置した「重ね合わせ試料」（難易度ダイヤル）。
- **V4（NABI + Light Drift / Fine-tuned, 小型モデル中心）**: 人工リンク後にごく少ステップの勾配微調整を許し、重み統計を自然学習分布へ馴染ませた半合成バリアント（InterpBench / SIIT との接続点）。

### 軸 3：敵対的対照群（Decoy & 3 群対照）
- **D0（Base Model）**: 無改変の自然学習モデル。
- **D1（Linked Model）**: 機能試料 + **無機能デコイ回路（同等ノルム・同等静的結合を持つが相殺・不発火）** を混在リンクし、メタデータを完全削除したブラインドバンドル。
- **D2（Disabled / Unlinked Model）**: `unlink` による構造撤去、およびランタイム 0 マスクによる機能無効化の 2 通りで、リンク副作用を分離。

---

## 6. 段階的実験計画（Phase A → D）

「既存実装ですぐ検証できること」から始め、各フェーズに **Go / Pivot 判定基準** を設ける。

### Phase A：3 群対照インフラ整備 & リンカ指紋トラップ監査（既存実装ベース・最優先）
- **使用資産**: `Nerune-89M-JA-v0.1.0`（＋新モデル）、[`nerune_bundle_cli.py`](../experiments/model_semantic_ir/nerune_bundle_cli.py)、[`nabi_comm_map.py`](../experiments/model_semantic_ir/nabi_comm_map.py)、[`audit_unlinked_stress.py`](../experiments/model_semantic_ir/audit_unlinked_stress.py)
- **実験内容**:
  1. **3 群対照の厳密計測（H1）**: Base / Linked（10・50・100 スキル + SR-Latch / Recency） / Unlinked・Zero-Ablated の 3 群で、非発火時および**発火最中**の層別残差ドリフト・LayerNorm 標準偏差変化 $\Delta\sigma/\sigma$・自然 Induction 精度・PPL を定量化。
  2. **無機能デコイ実験（H2 の第一関門）**: 現行 `nerune_bundle_cli.py` に近い配置で「静的結合係数は高いが出力が相殺されるデコイ回路」をリンクし、メタデータ秘匿状態で `comm-map` / `scan-heads` / 活性化分散がデコイと機能回路を誤認しないかテスト。
- **出口基準**: H1 の許容ドリフト上限と、静的解析がデコイにどれだけ騙されるか（ベースライン失敗率）を数値で確定。

### Phase B：小型モデル「マイクロ実験室」での人工 vs 自然 & 異構造比較（H2 / H3 / H4）
- **使用資産**: [`phase8b_multilayer_causal_lm.py`](../experiments/model_semantic_ir/phase8b_multilayer_causal_lm.py)、[`phase9b_das_subspace_abstraction.py`](../experiments/model_semantic_ir/phase9b_das_subspace_abstraction.py)、[`phase11e_text_semantic_extraction.py`](../experiments/model_semantic_ir/phase11e_text_semantic_extraction.py)（2〜4 層 Causal LM、CPU 数秒〜数十秒で反復可能）
- **なぜ小型モデルを挟むか**: 89M でいきなり勾配 DAS や自然回路学習を回すと計算コストと交絡因子が大きすぎる。小型モデルなら **「自然学習 Induction 回路」と「人工合成 Induction 回路（V1/V2/V3/V4）」を同一モデルへ厳密に並置** し、100% 制御された条件で仮説 H2〜H4 を叩き潰せる。
- **実験内容**:
  1. 2〜4 層 Causal LM を自然学習（連想検索 + 条件切替タスク）。
  2. 同一モデルに、同機能の人工回路（V1 標準 / V2 並列冗長 / V3 回転・重ね合わせ角 $\theta$ 変化 / V4 軽微微調整ドリフト）＋デコイを埋め込む。
  3. **ブラインド解析器の比較**: (i) 重み結合（RW-PCA）、(ii) 線形プローブ、(iii) 活性化パッチング、(iv) 直交 DAS を回し、**「V1→V2→V3→V4→自然学習回路」の順にどの手法がどこで壊れ、どの不変量が生き残るか** を測定。
- **出口基準**: V1〜V4 のすべてでデコイを弾き、かつ同一機能ペアを異機能ペアから分離できる「実装非依存の不変量セット」を特定（特定できなければ不変量定義を見直す）。

### Phase C：89M 実機向け「多様標準試料スイート」構築とブラインド検定（H2 / H3 / H4）
- **使用資産**: 89M モデル（`v0.1.0` および Colab 新モデル）＋新規拡張モジュール（例：`standard_specimen_suite.py`）
- **実験内容**:
  1. 現行の QA トリガ偏重を超え、**4 カテゴリ（情報伝達・状態保持・条件分岐・合成 DAG）× 各 2〜3 異構造バリアント＋デコイ** の標準試料を 89M へリンク可能にする（特に **人工 Induction / コピー回路** と **論理 AND / NOT ゲート** を追加）。
  2. スキル名・レーン・ヘッド配置メタデータをストリップしたブラインドバンドルを生成し、Phase B で生き残った解析パイプラインを 89M 規模で検証。
  3. 89M 内の **自然 Induction 回路（`L3H6 → L4H4/H8` 等）** と **人工 Induction 標準試料** を同一モデル内で直接比較（通信ランク、主角度、アブレーション耐性、LayerNorm 感度）。

### Phase D：自然学習回路への仮説転移 & 共通 S0/S1/S2 IR 拡張検証（H5 / H6）
- **実験内容**:
  1. **因果転移テスト（H5）**: Phase B/C で検証済みの診断テンプレート（状態保持検出・ゲート検出・部分空間介入）を、**ベース 89M モデル（および新マルチターン対話モデル）の未知の自然学習回路**へ適用。発見された候補に対し反事実的介入（Interchange Intervention）を行い、ランダム部分空間・相関プローブと比較。
  2. **共通 3-Tier IR スキーマ検証（H6）**: 人工回路（厳密契約）と自然回路（確率的・近似契約：ドメイン $D$・IIA・残差寄与率 $\rho$・アブレーション冗長指標）を同一 JSON/IR スキーマで記述し、Nerune Studio 上で双方を並べて比較可視化できるか検証。

---

## 7. 想定される主な限界・反例・リスク一覧

研究の健全性を保つため、以下の失敗モードを「隠すべき欠点」ではなく「定量化して報告すべき科学的境界」として扱う：

1. **コンパイラ指紋への過学習（Circularity Risk）**:
   - 人工回路が綺麗すぎると「NABI で作ったものだけ解読できる解読器」が出来上がる。→ **V2/V3/V4 バリアントと無機能デコイ**を必須の関門にする。
2. **重ね合わせ（Superposition）の過小評価**:
   - $G_{\text{NABI}}$ 空き次元（581/768）への直交配置は「自然界に滅多にない清潔な環境」である。→ 意図的に使用中空間へ角度 $\theta$ で重ね合わせる **V3 難易度ダイヤル** により、直交空間と高密度重ね合わせ空間の断絶を明示的に測る。
3. **LayerNorm 非線形結合による非独立性（CE4 / CE5 / CE10）**:
   - 残差ベクトルが直交していても LayerNorm の分散正規化で全次元が結合する。特に発火時の大振幅信号は自然回路のロジット温度を実効的に下げ得る。→ 3 群対照で $\Delta\sigma/\sigma$ と非ターゲット KL を必ず報告する。
4. **自然回路の冗長性・分散性（Hydra / Backup Effect）**:
   - 自然回路は単一ヘッドを切っても別ヘッドが補完するため、単純アブレーションでは過小評価されやすい。→ 人工側にも並列冗長バリアント（V2）を入れて挙動差を比較する。
5. **S2 因果表現の非一意性**:
   - 同じモデル動作に対して複数の人間可読な S2 プログラムが同等の IIA を持ち得る。→ 「唯一の正解ソースコード復元」を主張せず、「介入契約（IIA）と記述長（MDL）のパレート境界」として定式化する。
6. **89M 規模での計算資源制約**:
   - 89M への勾配ベース DAS（Stiefel 最適化）や大規模 Attribution Patching は NumPy CPU では重い。→ 小型モデル（Phase B）は CPU 高速反復、89M の勾配介入（Phase C/D）は PyTorch / Colab GPU 経路と接続して行う。

---

## 8. 最初に手をつけるべき最小ステップ（Next Action 案）

1. **Step 1（Phase A・最小実装）**: 既存 89M モデルで **3 群対照（Base / Linked / Unlinked + Runtime-Zero-Masked）の発火時・非発火時 LayerNorm 結合 & 自然回路ドリフト監査スクリプト** と、**無機能デコイ回路に対する `comm-map` ブラインド誤検出テスト** を回す。
2. **Step 2（Phase B・マイクロ実験室）**: `phase9b` / `phase11e` の 2 層 Causal LM を拡張し、**同一モデル内に「自然学習 Induction」と「人工合成 Induction（V1 標準 / V2 冗長 / V3 回転・干渉角 $\theta$）」＋デコイを並置**して、RW-PCA / Linear Probe / Activation Patching / DAS の回収率と不変量を実測する。
3. **Step 3（Phase C/D へ展開）**: Phase B で「指紋に騙されず自然回路にも通った手法」だけを選抜し、89M（＋新マルチターン対話モデル）の 4 カテゴリ標準試料スイートと未知自然回路の因果転移検証へ持ち上げる。
