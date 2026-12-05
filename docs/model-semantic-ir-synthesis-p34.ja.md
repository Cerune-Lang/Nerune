# Model Semantic IR 横断統合分析とエコシステム還元設計（P3-4）

> [!NOTE]
> **履歴スナップショット（Phase 3 完了時点）**: 本書は Phase 1〜3 の横断統合記録です。現行の最新状況は [ドキュメント総合案内](README.md) および [ルート README](../README.md) を参照してください。

## 1. 文書の位置づけ

本書は、[Nerune Issue #1](https://github.com/Cerune-Lang/Nerune/issues/1) および [研究設計文書](model-semantic-ir-research-design.ja.md) に基づいて実施した全 5 段階の検証実験（Phase 1、Phase 2、Phase 3 P3-1 / P3-2 / P3-3）から抽出された**共通原理・成立境界・失敗構造**を統合し、Nerune・Quantelia・Cerune の各プロジェクトへ何を持ち帰り、何を持ち帰らないかを整理する文書です。

根拠となる観測データと自動テスト（全 13 テスト通過済み）は [experiments/model_semantic_ir/README.md](../experiments/model_semantic_ir/README.md) に保存されています。

---

## 2. 全実験の俯瞰（Phase 1 → Phase 3）

| 実験フェーズ | 検証対象 | 主な観測結果 | 観測ファイル |
| --- | --- | --- | --- |
| **Phase 1** | 2D 1隠れ層 ReLU MLP（手組み・学習・対称性対照）、IR v0、Stage 1 vs Stage 2 | 抽出誤差 `0.0`、対称性一致 14/14。回帰は学習済みでも Stage 1 が 15/18（$I$ 漏洩 `0.0`）、分類は Stage 1 が 0/18・Stage 2 が 18/18。Stage 1 の未警告失敗（FN）は 0/42。 | [observations_phase1.json](../experiments/model_semantic_ir/observations_phase1.json) |
| **Phase 2** | IR v1（束正規化・Stage 1.5 出力層編集・死んだユニット再割当て・logit 安定化・連続 3 編集・2 隠れ層 MLP） | 分類 Stage 1.5（第1層固定）が学習済みで 17/18。束正規化で FP 警告 4→1。死んだユニット割当ては 14/14 で誤差 `0.0`（ハイブリッド 18/18）。連続 3 編集は分類 4/4・回帰ハイブリッド 4/4。2 隠れ層は対称性 6/6・Stage 2 18/18。 | [observations_phase2.json](../experiments/model_semantic_ir/observations_phase2.json) |
| **Phase 3 (P3-1)** | 高次元入力（$d = 8, 16, 32$）、格子不要 $\ell_1$ 解析境界＋モンテカルロ IR | 全次元で対称性一致 18/18。回帰 Bundle Stage 1 は $d=32$ でも 6/6（$I$ 漏洩 `0.0`）。分類は $d=32$ で全層 Stage 2 が 3/6 へ低下し、第1層固定 Stage 1.5（4/6）を下回った。希隅ユニット数が $d=8 \to 16 \to 32$ で 1→2→5 個へ増加。 | [observations_phase3_p31.json](../experiments/model_semantic_ir/observations_phase3_p31.json) |
| **Phase 3 (P3-2)** | 分布外 OOD シェル（$[-2, 2]^d \setminus [-1, 1]^d$、2D・16D）の外挿安全性と dead 監査 | 2D 分類 Stage 2 は ID `1.000` → OOD `0.784`（Locality `0.916`）へ劣化、Stage 1.5 は OOD `0.881`（Locality `0.966`）を維持。回帰 Bundle Stage 1 は OOD でも $I$ 漏洩 `0.0`。ID では厳密 dead だが OOD で目覚めるユニットを 2D で 1 個、16D で 2 個検出。 | [observations_phase3_p32_ood.json](../experiments/model_semantic_ir/observations_phase3_p32_ood.json) |
| **Phase 3 (P3-3)** | 2 隠れ層 MLP（`2 -> 6 -> 6 -> out`）の 5 編集部位比較（L1 / L2 / L3 / 全層 / 層間 dead 配線） | 分類では中間層 `layer2_only` が最小変更（L2 `2.38`）で 9/9、出力層 `layer3_readout_only` が OOD Locality 最高（`0.9756`）、入力直後 `layer1_only` が最弱。回帰の層間 dead 配線（ペア 5 件＋既存 L1→L2 dead タップ 1 件）は 6/6 で ID・OOD とも $I$ 漏洩 `0.0`、OOD MAE $E$ が全層の約 1/70。 | [observations_phase3_p33_multilayer.json](../experiments/model_semantic_ir/observations_phase3_p33_multilayer.json) |
| **Phase 4a** | IR v2 厳密化（5 状態分類・未丸め記録・2 層領域テーブル独立評価）、交絡分離対照実験、封印済み Locked Holdout | 2 層領域テーブル独立評価で未観測ミス（`0.02%〜1.62%`）を可視化。同一 4 出力で `CE`（Stage 1 `0/10`・Stage 1.5 `9/10`）vs `MSE-on-logits`（Stage 1 `10/10`・Stage 1.5 `7/10`）、同一 1 出力で `BCE` (`1/5`) → `Hinge` (`2/5`) → `MSE` (`5/5`) の単調スペクトルと双対性を単独実証。Locked Holdout（$37^\circ$ 4 ヒンジ、$d=2, 12$）は全方式 10/10（FN=0）。 | [observations_phase4a.json](../experiments/model_semantic_ir/observations_phase4a.json) |
| **Phase 4b** | オラクル非依存の汎用 IR 編集 DSL、ブラインド発見実験、有効意味複雑度 $k=2,4,6$（加法 vs AND/XOR 相互作用） | `secret_4hinge_mse` はブラインド発見で Precision `1.0`・Recall `1.0`・偽発見 `0`（汎用 DSL 編集 12/12）。一方 `secret_3hinge_bce` は偽発見 8 個で Precision `0.274`、2 層 AND/XOR は非一意分解（$k=2$ L1 Recall `0.0`）と領域数爆発（最大 873 領域・未観測率 9.38%）の崩壊境界を実測。 | [observations_phase4b.json](../experiments/model_semantic_ir/observations_phase4b.json) |
| **Phase 4c (RQ5)** | 通常 FT（対象のみ／リプレイ付き）、スクラッチ再学習、ブラックボックス残差アダプタと IR の 6 方式比較 | 幾何学的直接編集が可能な領域では `IR_direct_hybrid` がリプレイ FT より 40〜50 倍高速（勾配 0 回）・ID/OOD 漏洩 `0.0`・連続 3 編集 OOD 誤差 1/140 と圧倒。一方、非整列分類器での全層 `IR_stage2`（`1647 ms`・OOD `1/6`）は `FT_with_replay`（`289 ms`・`3/6`）や `BlackBox_residual`（`505 ms`・`5/6`・追加 +60 パラメータ）に劣ることを定量確認。 | [observations_phase4c.json](../experiments/model_semantic_ir/observations_phase4c.json) |

---

## 3. 全実験を貫く 6 つの共通原理

次元数（2D〜32D）、層数（1〜2 隠れ層）、タスク種別（分類・回帰）、編集回数（単発・連続 3 回）、評価領域（ID・OOD）を横断して確認できた共通原理を次の 6 点に整理します。

### 原理 1：対称性正規化の下で、書き戻しは「幾何学的直接編集」と「有限サンプル最適化」の二系統へ明確に分かれる

隠れ層の置換（$S_{H_1} \times S_{H_2}$）と ReLU の正スケーリング（$\mathbb{R}_+^*$）を除去する正規化 IR は、全実験を通じて抽出誤差 `0.0`・対称性一致率 100% で機能しました。そのうえでの書き戻しは、性質のまったく異なる2系統へ二分されます。

| 軸 | 幾何学的直接編集（Bundle Stage 1 / 厳密 Dead-Unit / 層間 Dead 配線） | 有限サンプル最適化（Stage 1.5 / Stage 2） |
| --- | --- | --- |
| 動作原理 | IR の法線・オフセット・余剰 dead ユニットへ直接パッチを書き込む | IR の規則から生成した独立アンカー点上で最小変更最適化を解く |
| 高次元耐性（$d = 32$） | **次元に依存せず不変**（$I$ 漏洩 `0.0`） | 全層最適化は $H \cdot d$ 増加で過学習（$d=32$ 分類で 3/6 へ低下） |
| OOD 外挿耐性 | **OOD でも $I$ 漏洩 `0.0`**（定義域証明付き dead 割当て時） | 入力層を動かすと傾き誤差が $\|x\|$ 倍に増幅し OOD で劣化 |
| 連続編集耐性 | 厳密に重ね合わせ可能（$I_{\text{joint}}$ MAE `0.0`） | 容量不足モデルで連続ドリフトが蓄積する |
| 適用限界 | 整列した意味超平面または証明済み dead ユニットが必要 | 非整列・多クラス結合モデルにも広く適用できる |

### 原理 2：学習時の損失関数が、重み空間の局所編集可能性を規定する

MSE 回帰のように入力空間の連続関数値そのものを拘束する損失では、勾配降下法が真のヒンジ超平面へ隠れユニットを自然に整列させるため、32 次元の密回転基底上でも Bundle Stage 1 が余弦類似度 `1.000`・不変集合漏洩 `0.0` で成立しました。対照的に、Cross-Entropy 分類のように相対的なクラス順位（`argmax`）のみを拘束する損失では、斜め傾きと多クラス出力結合が標準的に生じるため、単一ユニットの直接編集は破綻します。一方で、その冗長な斜めユニット群が豊富な区分線形基底となるため、第1層を凍結した出力層のみの凸編集（Stage 1.5）が学習済みモデルで高い有効性と OOD 耐性を発揮しました。

### 原理 3：編集前の構造検査による事前警告とハイブリッドルーティングが安全性を担保する

Phase 1・Phase 2・P3-1 を通じて、IR 上の事前競合検査（整列度・束内スプレッド・多クラス出力結合・証明済み dead 残数）は、**未警告のまま解析的パッチが失敗する事象（FN）を 0 件**に抑えました。この事前診断に基づき、「安全な直接編集 → 厳密 dead 割当て → 低自由度出力層編集 → 全層ソルバ」の順へルーティングするハイブリッド戦略により、タスク B の単発編集（18/18）および連続 3 編集（4/4）の双方で全件合格を達成しました。

### 原理 4：IR の性質は必ず「保証定義域 $D$」と組にした三値認識（存在・不存在・未知）で扱う必要がある

高次元ではモンテカルロ上で未発火でも角で発火し得る希隅ユニットが増加し（$d=32$ で 5 個）、さらに $D_{\text{ID}} = [-1, 1]^d$ 上で解析的に dead でも $D_{\text{OOD}} = [-2, 2]^d$ では活性化するユニットが実在しました（2D で 1 個、16D で 2 個）。「観測データで発火しなかった」ことと「定義域 $D$ 上で厳密に dead である」こと、さらに「定義域外 $D_{\text{OOD}}$ でも dead である」ことは別物であり、保証定義域の外側は常に `unknown` として扱う契約が必要です。

### 原理 5：多層ネットワークでは層ごとに編集の適性が分化する

2 隠れ層分類（P3-3）では、最小パラメータ変更で ID 編集を実現するのは**中間層（`layer2_only`: 9/9, L2 `2.38`）**、OOD の Locality を最も維持するのは**出力層（`layer3_readout_only`: OOD Locality `0.9756`）**であり、**入力直後（`layer1_only`）**は下流の折り畳み全体へ波及して最も壊れやすいという階層性が現れました。多層回帰では、層1・層2 の dead ユニットを繋ぐペア配線、あるいは既存の整列した層1特徴を層2の dead ユニットへ接続するクロスレイヤータップにより、全層最適化を大幅に上回る OOD 精度と厳密ゼロ漏洩が両立しました。

### 原理 6：編集前に固定する $(E, I, B)$ ホールドアウト集合が反証可能性の中核である

Issue #1 の議論から導入した「編集実行前の $(E, I, B)$ 固定」と「書き戻しソルバからの完全隔離」により、ID 上では見えにくい高次元過学習・OOD 外挿崩壊・連続編集ドリフトを客観的かつ再現可能に検出できました。

---

## 4. 各プロジェクトへの還元設計（責務の境界）

[Cerune エコシステムの役割分担](https://github.com/Cerune-Lang/Cerune/blob/master/docs/design/ecosystem.ja.md)（依存方向：`Nerune → Quantelia → Cerune`）に従い、各リポジトリへ持ち帰る対象と持ち帰らない対象を明確に区別します。

### 4.1 Cerune（言語本体）

- **現時点での言語仕様変更は行わない**。Issue #1 の当初方針どおり、Model Semantic IR のために特別な構文や IR 命令を Cerune 本体へ追加する必要はありません。
- 将来の Nerune / Quantelia 実装を支える基盤としては、既存の本体ロードマップ範囲（浮動小数点精度の一貫性、動的配列操作の拡充、可観測性の契約維持）で十分に接続できます。

### 4.2 Quantelia（汎用数値計算ライブラリ）

Quantelia は機械学習固有の概念（層、活性化、編集）を持たない原則を保ちつつ、今回の実験で必須だった次の汎用数値プリミティブを優先実装候補として位置づけます。

| 優先候補 | 具体的な演算 | Model Semantic IR 実験での用途 |
| --- | --- | --- |
| **ベクトル・行列ノルムと正規化** | $\ell_1$ ノルム、$\ell_2$ ノルム、単位化、余弦類似度 | 置換・正スケーリング正規化、超立方体上の厳密 $\ell_1$ 境界判定、束クラスタリング |
| **行列・アフィン演算** | 行列積 `matmul`、転置、アフィン写像 $A x + b$、要素ごとの `max(0, x)` | 順伝播、多層合成線形領域の厳密局所アフィン計算（$A_r = W_3 D_2 W_2 D_1 W_1$） |
| **決定論的集計と誤差計測** | 平均、最大絶対誤差（MaxAE）、MAE、条件マスク集計 | 独立評価集合 $E / I / B$ 上の忠実度・漏洩率・対称性誤差の検証 |

### 4.3 Nerune（機械学習ライブラリ）

Nerune では、基本的な学習基盤（Tensor / Linear / ReLU / Autograd / Optimizer）を段階的に整備するのと並行し、実験から実証された次の 4 つの抽象を「観測・編集可能なモデル検証層（Experimental）」の設計要件として取り込みます。

| モジュール候補 | 責務と契約 | Phase 1〜3 での根拠 |
| --- | --- | --- |
| **1. Canonicalizer & Domain Auditor** | 層ごとの置換・正スケーリング正規化と、明示した定義域 $D$ に対する $\ell_1$ 解析境界を用いた三値状態分類（`provably_dead(D)` / `provably_always_on(D)` / `boundary(D)` / `unknown(outside D)`）。 | P3-1（希隅分離）、P3-2（ID/OOD 目覚め監査）、Phase 1〜3 全対称性一致。 |
| **2. Semantic IR Extractor** | 正規化済み境界平面の束化（`PlaneBundle`）、観測領域の局所アフィン規則およびペアワイズ決定境界の抽出、編集前の競合診断（未整列・束スプレッド・多クラス結合・dead 残数）。 | Phase 1〜3 全解析パッチで FN = 0、Phase 2 で FP 4→1。 |
| **3. Safe Hybrid Edit Router** | IR の事前診断結果に応じて、`Bundle 直接パッチ → 定義域保証 Dead-Unit / 層間 Dead 配線 → 出力層限定凸編集（Stage 1.5）→ 中間層・全層 IR 制約ソルバ（Stage 2）` の優先順位で安全側の書き戻しを選択する。 | Phase 2 タスク B 18/18・連続 3 編集 4/4、P3-1 $d=32$ 逆転、P3-2 OOD 耐性、P3-3 層役割分化。 |
| **4. Pre-Edit $(E, I, B)$ Falsification Harness** | 編集前に IR 単独の予測から $(E, I, B)$（および任意で OOD シェル）を固定し、書き戻しソルバから完全隔離した状態で編集後モデルの Efficacy・Locality・Retention・OOD 劣化を自動判定する。 | Issue #1 コメント提案の実証、全 13 自動テストによる偽合格防止。 |

---

## 5. 現時点で未検証の範囲（次の研究ステージの候補）

Phase 1〜3 で扱ったのは、連続入力 $[-1, 1]^d$ 上の 1〜2 隠れ層 ReLU MLP（幅 3〜12、入力次元 2〜32）です。より一般的な深層学習モデルへ進むには、次の領域が未検証として残っています。

1. **非 ReLU 活性化関数（GELU / SiLU / LayerNorm）**：区分線形でない滑らかな活性化や正規化層を含むモデルでは、厳密な線形領域分割や $\ell_1$ 境界による厳密 dead 判定がそのまま使えないため、局所ヤコビアンや近似線形領域での IR 定式化が必要になる。
2. **Attention / Transformer 構造と離散トークン入力**：重みとトークン埋め込みの相互作用（QK 回路・OV 回路）と MLP 層の結合に対し、事前固定 $(E, I, B)$ プロトコルとハイブリッド編集ルーターがどこまで適用できるか。
3. **実データセット（ノイズ・曖昧境界を含むタスク）**：既知のオラクル関数ではなく、ノイズを含む実データ上で IR が「真の意味規則」と「過学習したノイズ境界」をどう区別できるか。
4. **Nerune（Cerune 言語）上での最小自己完結プロトタイプ**：Quantelia の基本線形代数と Nerune の初期 MLP が揃った段階で、今回の最小テストケース（2D 手組み＋対称性正規化＋$(E, I, B)$ 検証）を Cerune コードとして移植し、Cerune 本体の可観測性トレースと組み合わせた検証を行う。
