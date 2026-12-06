# Phase 1〜5c 人間向け研究解説書

[総合入口へ戻る](README.ja.md) | [数学的背景](02-math-foundations.ja.md) | [再点検・修正記録](01-audit-and-corrections.ja.md)

本書は、Nerune Issue #1 から始まった Phase 1〜5c の研究の歩みを、**「なぜその実験を設計し、なぜその結果になり、そこから次に何を疑ったのか」**という因果の流れに沿って順番に解説します。各主張には [6 区分根拠ラベル](01-audit-and-corrections.ja.md#1-主張の根拠-6-区分ラベル体系) を明記しています。

```mermaid
flowchart TD
    P1["Phase 1: 最小プロトタイプ (2D分類/回帰・IR v0)"] --> P2["Phase 2: 束正規化・Stage 1.5・Dead割当て・2層・連続編集"]
    P2 --> P3["Phase 3: 高次元d=8..32・OOD外挿・2層編集部位・横断統合"]
    P3 --> A1["外部監査①: 潜在バグ・丸め・交絡・オラクル依存の指摘"]
    A1 --> P4["Phase 4a/4b/4c: IR v2厳密化・交絡分離・汎用DSL/ブラインド発見・RQ5比較"]
    P4 --> C1["Cerune クロス言語再現 (4実行経路一致)"]
    C1 --> P5["Phase 5a/5b/5c: ノイズ・曲線タスク・滑らか活性化・深さL=1..4"]
    P5 --> A2["外部監査②＋対照再実験＋Quantelia還元＋本書整備"]
```

---

## Phase 1：最小プロトタイプと事前固定 $(E, I, B)$ 反証ハーネス

- **対応ファイル**：[ir_core.py](../../experiments/model_semantic_ir/ir_core.py), [tasks.py](../../experiments/model_semantic_ir/tasks.py), [writeback.py](../../experiments/model_semantic_ir/writeback.py), [run_phase1.py](../../experiments/model_semantic_ir/run_phase1.py), [test_phase1.py](../../experiments/model_semantic_ir/test_phase1.py), [observations_phase1.json](../../experiments/model_semantic_ir/observations_phase1.json)（丸め済み初期記録）

### 研究上の問いと仮説
- **問い**：小規模な ReLU MLP の重みから置換・正スケーリング対称性を除去した IR を抽出し、重みを触る前に固定した $(E, I, B)$ 上で編集の成否を反証テストできるか。
- **仮説**：1 隠れ層 ReLU MLP は区分線形関数であるため、正規化超平面から構成した IR は元モデルと一致し、直接パッチ（Stage 1）または IR 制約付きソルバ（Stage 2）で意味編集を書き戻せるのではないか。

### 実験設計・モデル・学習
- 2 次元 $D = [-1, 1]^2$ 上で 2 種類のタスクを用意：4 クラス分類（タスク A、Cross-Entropy＋L2）と 3 ヒンジ連続回帰（タスク B、MSE＋L2）。手組み（幅 3）＋学習済み（幅 6・12 × 3 シード）の計 14 モデルと、各モデルへ $S_H \times \mathbb{R}_+^*$ 対称性変換を施した対照モデルを検証。各モデルに対し 3 種類のオラクル指定編集を適用。

### 実測結果と成功・失敗メカニズム
- **対称性正規化と抽出**：全 14 モデルで対称性変換後の正規化 IR が一致（`[2: 指定条件下での実測結果]`、注：Phase 1 JSON では丸めにより `0.0` 表記、生値は機械精度 $10^{-16}\sim 10^{-15}$）。
- **タスク A（分類）**：手組みは Stage 1 `3/3` だが、学習済みは Stage 1 **`0/18`**・Stage 2 **`18/18`**。事前競合警告の未警告失敗は `FN = 0`（`[2: 指定条件下での実測結果]`）。
  - *メカニズム*：Cross-Entropy 学習では logit 差の符号しか拘束されないため、個々のユニットが斜めに傾き複数クラスへ同時寄与した。
- **タスク B（回帰）**：学習済みは Stage 1 **`15/18`**（正常学習 5 モデルでは `15/15`、$I$ 漏洩 `0.0`）、失敗 3 件は 6 ユニット中 3 個が死んだ容量不足モデル `B_trained_h6_s202` に集中。
- **限界と次への問い**：平行ユニットの重複による FP 警告（4 件）、分類で直接編集が全滅した問題、死んだユニットによる容量不足、分類 Stage 2 での生 logit 振幅発散（最大差 `94.5`）が残った。

---

## Phase 2：束正規化・Stage 1.5・Dead 割当て・連続編集・2 隠れ層

- **対応ファイル**：[phase2_ir_v1.py](../../experiments/model_semantic_ir/phase2_ir_v1.py), [run_phase2.py](../../experiments/model_semantic_ir/run_phase2.py), [test_phase2.py](../../experiments/model_semantic_ir/test_phase2.py), [observations_phase2.json](../../experiments/model_semantic_ir/observations_phase2.json)（丸め済み）

### 研究上の問いと仮説（H1〜H4）
1. **H1**：分類器では第 1 層の冗長な斜めユニット群を凍結し、出力層だけの凸最適化（Stage 1.5）で編集できるか。
2. **H2**：平行な重複ユニットを 1 つの束（Plane Bundle）へ統合すれば FP 警告を減らせるか。
3. **H3**：死んだユニットへ新規則を割り当てれば容量不足モデルを無漏洩で救えるか（H3a）。logit 振幅正則化で分類 Stage 2 の対称性ブレを抑えられるか（H3b）。
4. **H4**：連続 3 編集（H4a）および 2 隠れ層 MLP（H4b）へ拡張すると何が起きるか。

### 実測結果とメカニズム
- **H1（Stage 1.5）**：学習済み分類器で **`17/18`** 合格（Phase 1 の `0/18` から大幅改善）。逆に手組み幅 3 は基底不足で失敗し、「冗長な斜め基底が Stage 1.5 の燃料になる」という双対構造が見えた（`[2: 指定条件下での実測結果]`）。
- **H2（束正規化）**：タスク B の FP 警告が `4 → 1` へ削減（`FN = 0` 維持）。
- **H3a（Dead 割当て）**：適用可能な `14/14` 件すべてで ID 誤差ほぼゼロ（Phase 1 で全滅した `B_trained_h6_s202` も `3/3` 合格へ転換）。
- **H3b（logit 安定化）**：分類 Stage 2 の対称性対照間の生 logit 最大差が `94.54 → 13.42` へ約 1/7 に縮小。
- **H4a（連続 3 編集）**：タスク B のハイブリッド方針が `4/4` 合格（Stage 2 単体は容量不足モデルで `3/4` にドリフト）。
- **H4b（2 隠れ層）**：$S_6 \times S_6$ と正スケーリングの同時正規化が 6/6 一致（注：Phase 2 の 2 層評価器が `canon_model.forward` を呼んでいた盲点は Phase 4a で分離監査）。

---

## Phase 3（P3-1〜P3-4）：高次元・OOD 安全性・2 層編集部位・横断統合

- **対応ファイル**：[phase3_highdim.py](../../experiments/model_semantic_ir/phase3_highdim.py), [run_phase3_p31.py](../../experiments/model_semantic_ir/run_phase3_p31.py), [run_phase3_p32_ood.py](../../experiments/model_semantic_ir/run_phase3_p32_ood.py), [run_phase3_p33_multilayer.py](../../experiments/model_semantic_ir/run_phase3_p33_multilayer.py), [observations_phase3_p31.json](../../experiments/model_semantic_ir/observations_phase3_p31.json), [observations_phase3_p32_ood.json](../../experiments/model_semantic_ir/observations_phase3_p32_ood.json), [observations_phase3_p33_multilayer.json](../../experiments/model_semantic_ir/observations_phase3_p33_multilayer.json), [model-semantic-ir-synthesis-p34.ja.md](../archive/model-semantic-ir-synthesis-p34.ja.md)

### 研究上の問い
- **P3-1**：2D 格子を廃止し、$\ell_1$ 超立方体解析境界とモンテカルロプローブで高次元 $d = 8, 16, 32$ へ拡張できるか（ただし埋め込む意味構造自体は 2 次元部分空間 $k=2$）。
- **P3-2**：訓練領域 $D_{\text{ID}} = [-1, 1]^d$ の外側シェル $D_{\text{OOD}} = [-2, 2]^d \setminus [-1, 1]^d$ で各方式は安全か。
- **P3-3**：2 隠れ層 MLP でどの層を編集すると ID / OOD が最良か。

### 実測結果とメカニズム
- **P3-1（高次元埋め込み耐性）**：回帰 Bundle Stage 1 は $d = 8, 16, 32$ で `18/18`・`FN = 0`、Dead 割当て `17/17`。一方、$d = 32$ 分類の全層 Stage 2 は高次元過学習で `3/6` へ低下し、第 1 層固定の Stage 1.5（`4/6`）が逆転した。また**希隅ユニット**（4,096 点プローブで未発火だが超立方体の角で発火し得る）が $d = 8 \to 16 \to 32$ で `1 → 2 → 5` 個へ増加した（`[2: 指定条件下での実測結果]`）。
- **P3-2（OOD 安全性と定義域付き認識）**：2D 分類で全層 Stage 2 は ID `1.000` なのに OOD Efficacy `0.784` へ劣化（Stage 1.5 は `0.881`）。さらに **$D_{\text{ID}}$ 上で厳密 Dead なのに $D_{\text{OOD}}$ で目覚めるユニット**が 2D で 1 個、16D で 2 個実測され、「定義域 $D$ の外側は `unknown`」という契約の必要性が確定した（`[1: 数学的に導出された性質]`＋`[2: 指定条件下での実測結果]`）。
- **P3-3（2 層編集部位）**：2 層分類は ID 最小変更では `layer2_only`（`9/9`, L2 `2.38`）、OOD 安全性では `layer3_readout_only`（OOD Loc `0.9756`）が優位。2 層回帰では層間 Dead 配線（`6/6`）が `full_network` より OOD 誤差で約 70 倍高精度だった。

---

## Phase 4a・4b・4c：外部監査の反映・交絡分離・ブラインド発見・RQ5 比較

- **対応ファイル**：[phase4a_strict_ir.py](../../experiments/model_semantic_ir/phase4a_strict_ir.py), [phase4b_generic_blind.py](../../experiments/model_semantic_ir/phase4b_generic_blind.py), [phase4c_baselines.py](../../experiments/model_semantic_ir/phase4c_baselines.py), [run_phase4a.py](../../experiments/model_semantic_ir/run_phase4a.py), [run_phase4b.py](../../experiments/model_semantic_ir/run_phase4b.py), [run_phase4c.py](../../experiments/model_semantic_ir/run_phase4c.py), `observations_phase4{a,b,c}.json`（未丸め）

### Phase 4a（IR v2 厳密化・損失比較・Locked Holdout）
- **厳密化**：ユニット状態を 7 状態へ分離（$w=0, b>0$ の定数活性誤分類を修正）、未丸め IEEE 754 生値と 4 誤差階層を導入、2 層領域テーブル評価で `unknown_region`（2D で `0.02%〜1.62%`）を顕在化（なお領域キー計算は正規化モデルの活性化符号に依存）。
- **損失関数と教師情報量の比較**：同一構造（`2->12->4`）の `argmax` 編集で、`Cross-Entropy`（離散ラベル）は Bundle S1 `0/10`・Stage 1.5 `9/10`、`MSE-on-Logits`（連続 4D logit 教師）は Bundle S1 `10/10`・Stage 1.5 `7/10`。1 出力 2 値分類でも `BCE (1/5) → Squared Hinge (2/5) → MSE-on-Margin (5/5)` を観測。
  - *監査による正確化*：出力次元や `argmax` の不連続性は要因から分離できた一方、離散ラベルと連続ターゲットの**教師情報量の差**は依然として損失形状と結合している（`[2: 指定条件下での実測結果]`）。
- **Locked Holdout**：未使用の $37^\circ$ 回転 4 ヒンジ（$d = 2, 12$）・未知シードで 1 回限り評価し、Bundle S1 `20/20`・`FN = 0`・Dead 割当て `19/19`。

### Phase 4b（汎用 IR DSL・ブラインド発見・相互作用スケーリング）
- **オラクル排除**：抽出済み `bundle_id` のみ指定する `GenericIREditOp` を導入。
- **ブラインド発見（$d=6$, 事後開封）**：連続 MSE 4 ヒンジは `Precision = 1.0, Recall = 1.0, FP = 0` で回収・汎用編集 `12/12`。一方、順位 BCE 3 ヒンジは偽束平均 `8.0` 個で `Precision = 0.274` へ崩壊（`[5: 既知の失敗条件]`）。
- **相互作用スケーリング（$d=8$ 固定, $k=2, 4, 6$）**：AND/XOR 相互作用 2 層では観測領域数が `17.5 → 221 → 633.5`（最大 `873`）・`unknown_region_rate` 最大 `9.38%` へ急増。さらに $k=2$ 連続 AND では誤差 `0.00022` なのに Layer 1 再現率が `0.000` となり、**多層分解の非一意性**が実証された（`[5: 既知の失敗条件]`）。

### Phase 4c（RQ5：通常 FT・再学習・ブラックボックス残差との比較）
- **IR 優位領域（2D/16D 整列回帰・連続 3 編集）**：`IR_direct_hybrid` は 16D で `3.9 ms`（勾配 0 回・追加パラメータ 0・ID/OOD $I$ 漏洩 `0.0`）に対し `FT_with_replay` は `156 ms`。連続 3 編集の最終 OOD 全体 MAE は `0.0010` vs `0.1397`。
- **IR 非優位領域（非整列 2D Cross-Entropy 分類）**：全層 `IR_stage2`（`1647 ms`・OOD `1/6`）は `FT_with_replay`（`289 ms`・OOD `3/6`）と `BlackBox_residual`（`505 ms`・OOD `5/6`・追加 `+60` パラメータ・出自なし）の両方に劣った（`[5: 既知の失敗条件]`）。
- *公平性の注記*：計測時間には IR 抽出後の書き戻し時間を含み、最適化手法（FT / Stage 2 / Retrain）の反復予算やアンカー点数は固定設定下での比較である（`[2: 指定条件下での実測結果]`）。

---

## Phase 5a・5b・5c：ノイズ・曲線タスク・滑らかな活性化・深さスケーリング

- **対応ファイル**：[phase5a_noisy_curved.py](../../experiments/model_semantic_ir/phase5a_noisy_curved.py), [phase5b_smooth_activations.py](../../experiments/model_semantic_ir/phase5b_smooth_activations.py), [phase5c_deep_layers.py](../../experiments/model_semantic_ir/phase5c_deep_layers.py), [run_audit_controls.py](../../experiments/model_semantic_ir/run_audit_controls.py), `observations_phase5{a,b,c}.json`, [observations_audit_controls.json](../../experiments/model_semantic_ir/observations_audit_controls.json)

### Phase 5a（ノイズ耐性と非区分線形人工表形式ベンチマーク）
- **ノイズ掃引（ペア固定シード Control 1 含む）**：$d=6$ 4 ヒンジ MSE で $\sigma \le 0.10$ まで `Prec = 1.000, Rec = 1.000, FP = 0.00` を維持。$\sigma = 0.20$ で偽束が発生し、シード交絡を除いたペア対照では `Prec = 0.698, Rec = 0.917, FP = 2.00` へ劣化（`[2: 指定条件下での実測結果]`）。
- **曲線人工ベンチマーク（`curved_risk_corr_d6`・`friedman1_tabular_d6`）**：24 ユニットが圧縮比 `1.00〜1.02` で細分化（Bundle Shattering）。モデル自身の束に対する**代数的自己整合性は `6/6`（$I=0.0$）**の一方、人間の単一束直接編集は **`0/6`（全件事前警告 `FN=0`）**。Friedman #1 で自然発生した厳密 Dead ユニット 1 個への割当ては `1/1`（$I=0.0$）で成立。`Stage 1.5` は ID `6/6` だが OOD `1/6` に崩壊し、OOD は `FT_with_replay`（`5/6`）が優位だった（`[2: 指定条件下での実測結果]`＋`[5: 既知の失敗条件]`）。

### Phase 5b（滑らかな活性化関数：Softplus / GELU / SiLU）
- **対称性縮退と非単調極値上界**：全 7 活性化で $S_H$ は 21/21 一致、$\mathbb{R}_+^*$ は ReLU のみ成立し滑らか活性化では破れ（`0.039〜0.527`）。正側・負側極値 $z^*$ を含む解析上界は全ユニットで違反 0 件（監査で正側 65 点格子を厳密解析式へ修正済み）。
- **凸単調 vs 非単調の断絶**：`Softplus(β=20..2)` は単一束パッチ `3/3`・マージン拡大で漏洩減衰。一方、負のくぼみを持つ **`GELU`・`SiLU` は学習器が同一法線上に 2 本のシフト対を自発形成**し、単純直接パッチは `0/3` へ崩壊した（`[5: 既知の失敗条件]`）。
- **鋭さダイヤル $\gamma_{\text{alloc}}$ 付き $\varepsilon$-準 Dead 割当て**：手組みモデル（Part C）と自然学習モデル（Control 2）の双方で、`gelu`/`silu` とも $\gamma = 25, 50$ で ID/OOD 合格・ID 上界健全（`sound=True`）。ただし自然学習済み `softplus_b20` では**元ユニットの残留寄与（`2.56e-4`）が誤差の下限床**になることが判明し、また高 $\gamma$ は重みノルム増大を伴う。

### Phase 5c（深さ $L = 1, 2, 3, 4$ と深層 Dead チャンネル鎖）
- **深さスケーリング**：全 24 モデルで $L$ 層対称性正規化差 $\le 1.3 \times 10^{-15}$、IBP 違反 0 件（緩和ギャップ `0〜3`）。`and_xor` の未観測領域率は `0.04% → 0.34%` へ増加。
- **深さによる既存手法の崩壊**：最終層 `Readout-Only` は `additive` で ID すら `3/3 → 0/3` へ崩壊、`FT_with_replay` も OOD で `3/3 → 0/3`（`additive`）へ外挿崩壊した（`[2: 指定条件下での実測結果]`）。
- **深層 Dead チャンネル鎖**：
  - 自然 Dead 鎖（`5/5`）：ID は `5/5` 厳密 `0.0` 漏洩。OOD は `5/5` 合格だが**うち 2 件は ID-dead ユニットの OOD 目覚めにより非ゼロ漏洩**（`2.74e-5`, `1.99e-3`）。`R=2.0` IBP 監査で事前検出できることを Control 3 で確認。
  - 予約 Dead 鎖（学習後追加 `24/24`＋学習時凍結確保 Control 3）：$L=4$（基本 `249`＋予約 `+58`、編集時 `+0`）で ID/OOD とも `mae_I = 0.0` を達成。

---

## Cerune / Quantelia への還元状況（クロス言語再現）

- **Nerune（Cerune 実装）**：[src/semantic_ir.ceru](../../src/semantic_ir.ceru) / [examples/model_semantic_ir_v2.ceru](../../examples/model_semantic_ir_v2.ceru) — IR v2 コア契約を Cerune で実装し、解析的重みモデル上で Cerune 4 実行経路（`run` / `run-mir` / `run-mir --ssa` / `run-vm`）の完全一致および Python 実装との数値一致を確認（注：同一開発者によるクロス言語再現であり、第三者独立再現ではない）。
- **Quantelia（汎用数値基盤）**：`src/{shape,tensor_f32,tensor_f64,linalg,interval,error_tier}.ceru` および `examples/{basic_tensor,observable_numerics}.ceru` — ML 非依存の汎用数値・区間演算・誤差階層プリミティブを分離実装し、4 実行経路での完全一致を確認。
