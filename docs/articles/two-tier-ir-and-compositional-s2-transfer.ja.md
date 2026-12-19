# 双方向コンパイラの第 2 研究サイクル：二層標準形 IR・半球不変 SISM（72 試行）・ラベルフリー S2 純度ゲート・双直交 2 変数合成移植

[English](two-tier-ir-and-compositional-s2-transfer.en.md) | [前編（M1–M5 科学サイクル）](semantic-ir-simplification-and-scientific-cycle.ja.md) | [研究ロードマップ](../specs/bidirectional-compiler-research-roadmap.ja.md) | [ドキュメント案内](../README.md)

---

## 要旨（Executive Summary）

第 1 研究サイクル（M1–M5, PR #12〜#14）では、「14B モデルが本来ゼロの回路を 141 パラメータへ膨張させた現象」を起点に、Semantic IR 厳密等価単純化・反例 5 ファミリー分類・120 試行ツール分離 CEGIS・異種モデル間 S2 移植・Paletta 6 経路暗号検証を一貫実証した。一方で M3・M4 の実測は、**次の 2 つの本質的なボトルネック**を露呈させた。

1. **M3 で発見した正規化と編集自由度の衝突（`T9` 全スケール未解決）**: ゼロオフセット除去（$\operatorname{relu}(x - 0) \to \operatorname{relu}(x)$）は評価・検証用には最小だが、編集用テンプレートから節点スロットを消去し、連続パラメータ最適化の自由度を凍結してしまう。
2. **M4 で発見したソース抽出ノイズ伝播と単一変数限界**: ブラインド抽出した `GPT-2 Small`（純度 `0.825`）が `Qwen2.5-0.5B` へ `OOD ΔPPL +13.43` の劣化を伝播させ、かつ移植は単一二値変数（`IO_POSITION` のみ）に留まっていた。

本稿はこれら 2 課題を **Track A（PR #15）** と **Track B（PR #16）** として理論化・形式化・実装・実測した **第 2 研究サイクル（Cycle 2）** の統合記録である。主な結果は以下の通り。

- **Track A — 二層標準形 IR（`EvaluationCanonical` vs `ParameterizedCanonical`）・半球不変 SISM・Lean 4 `T107`–`T108` / `CE27`（全 139/139 宣言）・72 試行実測**:
  - ゼロオフセット除去による節点凍結を任意の線形順序体 `[LinearOrderedField F]` 上の普遍反例 **`CE27`**（任意係数 $a \in F$ でミニマックス誤差 $\ge 1/3 > 0$）として Lean 4 で機械証明し、二層標準形の健全性（`T107`・`T108`）を合わせて **139/139 宣言**（112 定理・27 反例、`sorryAx`・独自公理ゼロ）を検証した。
  - Rust 単純化器（`src/ir_simplify.rs` / `nerune-neir simplify --preserve-knot-slots`）に `ParameterizedCanonical` モードと深さ 1 線形キャリアの正マージン（`+1.0`）を実装し、さらに連続領域差分検証器（`src/diff_verify.rs`）を反平行対（$z \approx -s \cdot z_{\text{ref}}$, `T88 + T104`）まで 1-box で厳密相殺する **半球不変 SISM（Hemisphere-Invariant SISM: HI-SISM）** へ拡張した。
  - M3 の 10 題に 3D 非対称区分線形（`T11`）と不可約深さ 2 Telgarsky のこぎり波（`T12`）を加えた **12 課題 × 3 スケール（`gemma3:4b` / `qwen2.5-coder:7b` RTX 3070 + `qwen2.5-coder:14b` Colab T4）× 2 アーム＝計 72 実測試行**において、連続認証合格率が **`27/36 (75.0%) → 33/36 (91.7%)`** へ向上（偽合格 **`0/33 = 0.0%`**）、不可約深さ 2 **`T12`** が **`0/3 → 3/3 (100%)`**、凍結されていた **`T9`** が **`0/3 → 2/3`**（4B・14B で各 1 LLM 呼出・`13p`・認証上界 `2.71e-7`）へ突破した。さらに 14B 総 LLM 時間は **`395.5s → 171.5s`（`2.31×` 高速化）**、ソルバ時間は **`25.96s → 1.58s`（`16.5×` 高速化）**した。一方、`7B T9` の 11 次元局所極小（誤差 `0.0188`）は正直な最適化境界として記録した。
- **Track B — ラベルフリー S2 純度ゲート（Python + Pure Rust）・100% ブラインド 2 変数直交逐次分離・双直交出力基底による異種モデル間合成移植**:
  - 正解ラベルを一切使わず `causal_cut_score >= 0.70` と `split_half_agreement >= 0.85` を強制する **ラベルフリー S2 自己監査純度ゲート（`REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`）** を Python と Pure Rust（`nerune-neir verify-s2`）の双方へ実装した。連結グラフ密度（`n_fit=200`、40 節点 Erdős–Rényi 連結閾値 $N\ln N / 2 \approx 74$ 超）のもとで、`Qwen2.5-0.5B`（`L13 RARE_DUP_2`, 純度 `1.000`, `cut=0.920`, `split_half=0.990`）を合格させつつ、ノイズ源であった `GPT-2 Small`（`L8 END`, 純度 `0.825`, `cut=0.589`, `split_half=0.635`）を Python・Rust 双方でフェイルクローズド隔離した（同時に `n_fit=96` 疎グラフでの偽隔離 `split_half=0.700` という手法前提も定量化した）。
  - **100% ブラインド 2 変数逐次分離の発見**: `Qwen2.5-0.5B`（`L13 RARE_DUP_2`）上で、ブラインド発見した `V1 = IO_POSITION`（純度 `1.000`）を直交射影除去（$H_\perp = H_c - (H_c u_1) u_1^\top$）した残差の無監督 PC1 が、**ラベルゼロで `V2 = SUBJECT_GENDER` を純度 `1.000`（40/40, 夾角 `89.41°`, 因果 KL 乖離 `423×`）で完全発見**することを実証した（対照的に `GPT-2 Small` `L8 END` ではテンプレート構文分散が支配し `0.500` に留まる）。
  - **出力埋め込みクロストークの発見と双直交基底による解消**: 異種モデル間 2 変数並列モジュール結合（`Module_POS ⊕ Module_GENDER`）でギリシャ文字出力トークン `{" alpha", " beta"}` vs `{" gamma", " delta"}` を素朴に書き込むと、学習済み出力埋め込みの高い余弦類似度（`GPT-2` で **`0.9437`**）により最大 **`14.18` ロジット**のモジュール間クロストークが発生し、未見合成正答率が `100% → 87.5%`（`SmolLM2-135M` では `GENDER` が `100% → 50%`）へ劣化することを発見した。最終段正規化重みを織り込んだ **双直交出力基底 $W = R(R^\top R)^{-1}$**（LayerNorm 向け零平均拘束付き）により、クロストークを **`27.3×`〜`322×`** 削減し：
    - **完全ブラインド `Qwen2.5-0.5B → GPT-2 Small`**: 未見第 6 テンプレート・未見名前対 16 問の 4 状態並列合成 **`100.0% (16/16)`**・可換性最大差 **`2.29e-5`**・独立アンリンク **`0.0`**・不変集合 $I$ 逆転 **`0/6`**（L1 `0.0`）・未見散文 **`ΔPPL = 0.000000`**・4 状態連言読出 **`93.75% (15/16)`**（偶然 `25%`）を達成。
    - **逆方向 `GPT-2 Small（H7 因果抽出）→ Qwen2.5-0.5B`**: 無バイアス斉次 SwiGLU（`L23`）上で 4 状態並列合成 **`100.0% (16/16)`**・4 状態連言読出の **全 151,936 語彙 Top-1 `100.0% (16/16)`** を達成（一方で未見散文 `ΔPPL = +0.69〜+2.43` は多分岐 SwiGLU 負円錐の課題として正直に記録）。
    - **小型容量対照 `Qwen2.5-0.5B → SmolLM2-135M`**: 双直交化で `GENDER` モジュール合成が `50% → 100% (16/16)` へ完全回復（`ΔPPL = -0.0053`）する一方、`IO_POSITION` は `50%` のまま留まり、135M モデル固有の表現容量境界を明瞭に分離した。

---

## 1. Track A：二層標準形 IR・半球不変 SISM・72 試行実測

### 1.1 反例 `CE27` の定式化と Lean 4 機械証明（139/139 宣言）

M3 の `T9_iwsp_2d_abs_l1_synth`（仕様 $f^*(x_0, x_1) = 1.2|x_0 - 0.25| + 0.8|x_1 + 0.3| - 0.5$）では、初期テンプレートの `relu(x0 - 0.0)` が評価用正規化パスにより `relu(x0)` へ簡約された結果、数値ソルバが編集できる定数スロットから節点オフセット $t$ が消滅し、全スケール（4B/7B/14B）が未解決に陥った。

[`experiments/formal_verification/NeruneVerify/SemanticSimplify.lean`](../../experiments/formal_verification/NeruneVerify/SemanticSimplify.lean) において、この現象を任意の線形順序体 `[LinearOrderedField F]` 上で形式化した（全 **139/139 宣言**、`sorryAx`・独自公理ゼロ）。

- **`T107`（`parameterized_zero_offset_slot_exact`）**: $\operatorname{relu}(u - 0) = \operatorname{relu}(u)$ であり、ゼロオフセットスロット `(u + 0.0)` を明示保持しても評価意味論は厳密不変である。
- **`T108`（`two_tier_eval_param_roundtrip_sound`）**: `ParameterizedCanonical` 表現 $f_{\text{param}}$ と `EvaluationCanonical` 表現 $f_{\text{eval}}$ が一致し、$f_{\text{eval}}$ が仕様 $h$ に $\varepsilon$ 以内で認証されていれば、三角不等式により $f_{\text{param}}$ も $h$ に $\varepsilon$ 以内で認証される。
- **`CE27`（`zero_offset_elision_freezes_knot_counterexample`、`F5` ファミリーへ編入）**: 目標 $f^*(x) = \operatorname{relu}(x - 1)$ に対し、ゼロオフセット除去で節点が $0$ に固定された族 $g_a(x) = a\operatorname{relu}(x)$ は、任意の $a \in F$ について

$$1 \le 2\,|g_a(1) - f^*(1)| + |g_a(2) - f^*(2)|$$

を満たすため、2 点 $\{1, 2\}$ 上のミニマックス近似誤差は $\ge 1/3 > 0$ から決して縮小できない。

### 1.2 二層標準形 IR と半球不変 SISM（HI-SISM）

M3 の失敗原因は単純化器だけでなく、検証器側にもあった。`T9` のような非二進有理節点（$x_1 = -0.3$）を持つ 2D 絶対値関数を、`EvaluationCanonical` 側（$2\operatorname{relu}(x_1 + 0.3) - (x_1 + 0.3)$）と仕様側（$\operatorname{relu}(x_1 + 0.3) + \operatorname{relu}(-x_1 - 0.3)$）の間で照合すると、従来の同符号 SISM（$z \approx +s \cdot z_{\text{ref}}$ のみ一致）では反対半球対 $\operatorname{relu}(-u)$ のノイズ記号が整合せず、BnB で `0.008` の偽ギャップが残留した。さらに深さ 1 のアフィン残差キャリアが領域角点でちょうど `0.0` に接していたため、線形緩和に角キンク誤差が生じていた。

Track A（PR #15）では以下 3 点を Rust 実装（[`src/ir_simplify.rs`](../../experiments/bidirectional_compiler/src/ir_simplify.rs), [`src/diff_verify.rs`](../../experiments/bidirectional_compiler/src/diff_verify.rs), [`src/looped_transformer.rs`](../../experiments/bidirectional_compiler/src/looped_transformer.rs)）へ統合した。

1. **二層標準形（`CanonicalTier`）**:
   - `EvaluationCanonical`: 従来の評価・検証向け最小標準形（ゼロオフセット除去あり）。
   - `ParameterizedCanonical`（`nerune-neir simplify --preserve-knot-slots`）: 隠れニューロンの `relu(a * x + 0.0)` バイアススロットと深さ 2 の各層定数スロットを明示保持し、かつ冗長な深さ 2→1 縮約・相殺キンク除去・共線統合はそのまま実行する。
2. **アフィン残差キャリアの厳密正マージン（`+1.0`）**: 深さ 1 残差キャリアの下界を常に $\ge +1.0$ へ保つことで角キンク緩和誤差を消去。
3. **半球不変 SISM（HI-SISM: `T88 + T104`）**: `zonotope_relu_elem_sism` で反平行対 $z \approx -s \cdot z_{\text{ref}}$（$s > 0$）を検出した際、恒等式 $\operatorname{relu}(-s u) = s(\operatorname{relu}(u) - u)$ により同一ノイズ記号 $\varepsilon_k$ を共有する。さらに `InconclusiveWithinBudget` 時に `T106` に基づく標準形整列 SISM フォールバックを適用する。

この結果、`T9` の異表現間（`13p` vs `17p`）は `1` ボックス近傍で **`max_diff_ub = 2.71e-7`** へ即座に厳密認証されるようになった。

### 1.3 12 課題 × 3 スケール＝72 実測試行の結果

M3 の `T1`–`T10` に新規 2 課題を加えた 12 課題で、`arm4_eval_canon`（単一層標準形）と `arm5_two_tier_param_canon`（二層標準形 `--preserve-knot-slots`）を実 LLM で比較した。凍結データ：[`observations_cycle2_two_tier_iwsp_local.json`](../../experiments/model_semantic_ir/observations_cycle2_two_tier_iwsp_local.json)（RTX 3070, 48 試行）、[`observations_cycle2_two_tier_iwsp_colab_14b.json`](../../experiments/model_semantic_ir/observations_cycle2_two_tier_iwsp_colab_14b.json)（Colab Pro T4, 24 試行, 生 JSON SHA-256 `ac401e36...`）。

- **`T11_3d_asymmetric_piecewise`**: 3 次元非対称区分線形 $0.9\operatorname{relu}(x_0 - 0.3) - 0.6\operatorname{relu}(x_1 + 0.25) + 0.7\operatorname{relu}(x_2 - 0.2) + 0.2 x_0 - 0.15$ on $[-1, 1]^3$
- **`T12_irreducible_depth2_sawtooth`**: 不可約な深さ 2 Telgarsky のこぎり波 $2\operatorname{relu}(0.5 - 2\operatorname{relu}(x_0 - 0.25) + 2\operatorname{relu}(x_0 - 0.75)) - 0.3$ on $[0, 1]$（`ir_simplify` が深さ 2→1 縮約を正直拒否しつつ、二層標準形が 2 層テンプレートの節点スロットを保持するかを検証）

| モデル（環境） | アーム | 全 12 題合格 | 偽合格 | `T9`（`CE27`） | `T11`（3D） | `T12`（深さ 2） | 総 LLM 時間 | ソルバ時間 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma3:4b` (RTX 3070) | `arm4_eval_canon` | `8/12 (66.7%)` | `0` | FAIL | PASS | FAIL | `81.3s` | `12.96s` |
| `gemma3:4b` (RTX 3070) | **`arm5_two_tier_param_canon`** | **`11/12 (91.7%)`** | **`0`** | **PASS (`1c, 13p`)** | **PASS (`1c, 16p`)** | **PASS (`2c, 9p`)** | **`41.8s` (`1.94×`)** | **`1.64s` (`7.9×`)** |
| `qwen2.5-coder:7b` (RTX 3070) | `arm4_eval_canon` | `10/12 (83.3%)` | `0` | FAIL | PASS | FAIL (`39p`) | `82.8s` | `27.87s` |
| `qwen2.5-coder:7b` (RTX 3070) | **`arm5_two_tier_param_canon`** | **`11/12 (91.7%)`** | **`0`** | FAIL（後述） | **PASS (`1c, 16p`)** | **PASS (`2c, 9p`)** | **`44.0s` (`1.88×`)** | `20.65s` |
| `qwen2.5-coder:14b` (Colab T4) | `arm4_eval_canon` | `9/12 (75.0%)` | `0` | FAIL | PASS | FAIL | `395.5s` | `25.96s` |
| `qwen2.5-coder:14b` (Colab T4) | **`arm5_two_tier_param_canon`** | **`11/12 (91.7%)`** | **`0`** | **PASS (`1c, 13p`)** | **PASS (`1c, 16p`)** | **PASS (`2c, 9p`)** | **`171.5s` (`2.31×`)** | **`1.58s` (`16.5×`)** |
| **3 スケール合計（72 試行）** | **`arm4 → arm5`** | **`27/36 (75.0%) → 33/36 (91.7%)`** | **`0/33 (0.0%)`** | **`0/3 → 2/3`** | **`3/3 → 3/3`** | **`0/3 → 3/3 (100%)`** | **`559.6s → 257.3s` (`2.17×`)** | **`66.79s → 23.86s` (`2.80×`)** |

注目すべき点：
1. **モデル規模ではなく IR 表現が支配**: 二層標準形により、**4B モデル（`11/12 = 91.7%`）が単一層標準形の 14B モデル（`9/12 = 75.0%`）を逆転**し、14B 自体は深層課題 9/9（100%）を制覇した。
2. **不可約深さ 2（`T12`）の完全突破**: 7B は `arm4` で `39p` に膨張して失敗していたが、`arm5` では 4B/7B/14B 全スケールが **`9` パラメータ・深さ 2・2 LLM 呼出**で認証上界 `1.65e-7` に収束した。
3. **正直な最適化境界（`7B T9` と `14B T7`）**: `qwen2.5-coder:7b` の `T9` は二層標準形によって `13p` 構造と節点スロットを正しく保持したものの、LLM が出力した初期係数 `a = 2.0` 付近から 11 パラメータ非凸空間の局所極小（最大残差 `0.0188 > 1e-3`）に留まった。また `14B T7` は `while` ループ構文エラーで 6 ターン上限に達した。これらは IR ではなく非凸数値最適化とコード構文生成の正直な残課題である。

---

## 2. Track B：ラベルフリー S2 純度ゲートと双直交 2 変数合成移植

### 2.1 ラベルフリー S2 自己監査純度ゲート（Python + Pure Rust）と Erdős–Rényi 連結閾値

M4 で `GPT-2 Small` のブラインド抽出（未開示純度 `0.825`）が `Qwen2.5-0.5B` へ `OOD ΔPPL +13.43` の劣化を伝播させた問題に対し、**正解ラベルを一切参照せずに**抽出品質を自己監査する新拒否コード **`REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`** を Python（[`common_semantic_ir.py`](../../experiments/model_semantic_ir/common_semantic_ir.py)）と Pure Rust（[`src/common_semantic_ir.rs`](../../experiments/bidirectional_compiler/src/common_semantic_ir.rs) / `nerune-neir verify-s2`）の双方へ実装した。

ゲートは以下の 2 つの完全ラベルフリー指標を要求する：
1. **`causal_cut_score >= 0.70`**: 符号付き因果グラフの異状態ペア切断率＋同状態ペア一致率 $- 1$。
2. **`split_half_agreement >= 0.85`**: 無ラベル介入ペア集合を互いに素な 2 半分へ 5 回決定論的分割し、各半分から独立に復元した二値分割間のビット反転商での一致率平均。

実モデル（[`observations_cycle2_s2_compositional_transfer.json`](../../experiments/model_semantic_ir/observations_cycle2_s2_compositional_transfer.json)）での実測は、**グラフ疎性に関する重要な手法境界**も同時に明らかにした。

| ソースモデル（発見部位） | ペア数 `n_fit` | `causal_cut_score` | `split_half_agreement` | ゲート判定 | `claims_transfer_ready=true`（Python / Rust） | 未開示正解純度（事後監査） |
| --- | --- | --- | --- | --- | --- | --- |
| `Qwen2.5-0.5B` (`L13 RARE_DUP_2`) | `96`（疎グラフ） | `0.9434` | `0.7000`（`min 0.55`） | **偽隔離（疎グラフ境界）** | REJECT / REJECT | `1.000` (`40/40`) |
| **`Qwen2.5-0.5B` (`L13 RARE_DUP_2`)** | **`200`（連結）** | **`0.9202`** | **`0.9900`**（`min 0.95`） | **PASS** | **ACCEPT / ACCEPT** | **`1.000` (`40/40`)** |
| **`GPT-2 Small` (`L8 END`)** | **`200`（連結）** | **`0.5893`** | **`0.6350`**（`min 0.525`） | **QUARANTINE** | **REJECT / REJECT**（`REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`） | `0.825` (`33/40`) |
| `GPT-2 Small` 上位候補 3 部位すべて | `200`（連結） | `0.568`〜`0.696` | `0.600`〜`0.730` | **全 3 部位 QUARANTINE** | 誠実隔離記録（`claims_transfer_ready=false`）は ACCEPT / ACCEPT | `0.500`〜`0.825` |

40 節点グラフで `n_fit = 96` を 2 分割すると各半分の辺数が ~35 本となり、Erdős–Rényi 連結閾値 $N\ln N / 2 \approx 74$ 本を下回って連結成分が分断されるため、`Qwen2.5` でも `split_half` が `0.700` へ低下する。双方を同一の連結予算 `n_fit = 200` に揃えると、`Qwen2.5`（`0.920 / 0.990`）と `GPT-2`（`0.589 / 0.635`）が **ラベルゼロで明瞭に分離**された。

### 2.2 100% ブラインド 2 変数逐次分離（`POS ⊥ GENDER`）と部位依存境界

5 テンプレート × 2 名前対 × $2\times 2$ 要因配置の 40 問（および未見第 6 テンプレート × 未見交差性別 4 名前対＝**16 問**）を用い、第 1 変数 `V1 = IO_POSITION` と第 2 変数 `V2 = SUBJECT_GENDER` の抽出を検証した。

- **`Qwen2.5-0.5B`（`L13 RARE_DUP_2`）**: ブラインド抽出した `V1` 軸 $u_1$ を直交射影除去（$H_\perp = H_c - (H_c u_1)u_1^\top$）した残差の第 1 主成分（PC1）を取るだけで、**ラベルを一切用いずに `V2 = SUBJECT_GENDER` が未開示純度 `1.000`（40/40）で完全発見**された（生夾角 **`89.41°`**、`split_half = 0.870`、1D 反事実介入の異状態 vs 同状態 KL 比 **`0.5738 / 0.00136 = 423×`**、`v2_causal_cut_score = 0.9375`）。両変数の品質ゲートを含む署名付き 2 変数 S2 契約（`nerune-common-semantic-ir-v1`）は Python・Pure Rust 双方でバイト厳密合格した。
- **正直な対照境界（`GPT-2 Small` `L8 END`）**: `END` トークン位置では 5 テンプレートの構文差が支配するため、直交除去後の無監督 PC1 は純度 **`0.500`**（偶然水準）に留まる。そのため逆方向移植（`GPT-2 → Qwen2.5`）では、ブラインド抽出の失敗を隠さず隔離したうえで、明示的にラベル付き要因対照（`h7_factorial_causal_subspace`、`V1=1.000, V2=1.000`, 夾角 `83.11°`）へ切り替えてターゲット側コンパイル能力を分離評価した。

### 2.3 出力チャネル非直交クロストークの発見と双直交出力基底 $W = R(R^\top R)^{-1}$

2 変数を独立な Read-Only オーバーレイモジュール `Module_POS`（2 ユニット → `{" alpha", " beta"}`）と `Module_GENDER`（2 ユニット → `{" gamma", " delta"}`）としてターゲット層 $L_{\text{last}}$ に並列結合（`A ⊕ B`）した初回実測において、**名目上は互いに素な出力トークンを選んだにもかかわらず、巨大なモジュール間クロストークが発生する**現象を観測した。

原因を最終段正規化重み $g = w_{\text{norm\_f}}$ 付きの実効読出ベクトル $r_k = \operatorname{diag}(g) e_k$（LayerNorm では零平均化）のグラム行列で解剖したところ、ギリシャ文字トークン群の最大非対角余弦類似度が **`GPT-2 Small` で `0.9437`**、**`SmolLM2-135M` で `0.7747`**、**`Qwen2.5-0.5B` で `0.6796`** に達していた。

そこで 4 本の読出列 $R = [r_\alpha, r_\beta, r_\gamma, r_\delta] \in \mathbb{R}^{d \times 4}$ に対し、厳密双直交条件 $R^\top W = I_4$ を満たす最小ノルム書込基底

$$W = R\,(R^\top R)^{-1}$$

（LayerNorm 向けには零平均拘束 $\mathbf{1}^\top W = 0$ を付加）を適用し、素朴な生埋め込み書込（Naive）との制御比較を 3 異種モデル対で実施した。

| 移植方向（ソース抽出方式） | 書込基底 | 出力間最大余弦 | `POS→GEN` クロストーク | 単体 `POS` / `GEN` | 合成 `A⊕B` 4 状態積精度 | 可換差 `|AB−BA|` | 独立 Unlink | 4 状態連言（4 択 / 全語彙 Top-1） | 不変 $I$ 逆転 / 未見 `ΔPPL` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen2.5 → GPT-2`（**両変数 100% ブラインド**） | Naive 生埋め込み | `0.9437` | `14.18` logits | `1.00 / 1.00` | `0.875` (`14/16`) | `1.91e-5` | `0.0` | — | — |
| **`Qwen2.5 → GPT-2`**（**両変数 100% ブラインド**） | **双直交 $W=R(R^\top R)^{-1}$** | `0.9437` | **`0.519`**（**`27.3×` 削減**） | **`1.00 / 1.00`** | **`1.000` (`16/16`)** | **`2.29e-5`** | **`0.0`** | **`93.75% (15/16)`** / `62.5%` | **`0/6`** / **`0.000000`**（並列・連言とも） |
| `GPT-2 → Qwen2.5`（H7 因果抽出） | Naive 生埋め込み | `0.6796` | `10.76` logits | `1.00 / 1.00` | `1.000` (`16/16`) | `2.29e-5` | `0.0` | — | — |
| **`GPT-2 → Qwen2.5`**（H7 因果抽出） | **双直交 $W=R(R^\top R)^{-1}$** | `0.6796` | **`0.708`**（**`15.2×` 削減**） | **`1.00 / 1.00`** | **`1.000` (`16/16`)** | **`1.14e-5`** | **`0.0`** | **`100.0% (16/16)` / `100.0% (16/16)`** | **`0/6`** / `+2.43`（並列）・`+0.69`（連言） |
| `Qwen2.5 → SmolLM2-135M`（容量対照） | Naive 生埋め込み | `0.7747` | `3.105` logits | `0.50 / 1.00` | `0.250`（`GEN` が `0.50` へ崩壊） | `7.15e-6` | `0.0` | — | — |
| **`Qwen2.5 → SmolLM2-135M`**（容量対照） | **双直交 $W=R(R^\top R)^{-1}$** | `0.7747` | **`0.00965`**（**`322×` 削減**） | `0.50 / 1.00` | **`0.500`**（**`GEN 1.00` 完全回復**） | **`7.63e-6`** | **`0.0`** | `43.75%` / `0.0%` | **`0/6`** / **`-0.0053`**（連言 `-0.0063`） |

### 2.4 正直な適用限界と反例境界

1. **共有出力チャネル衝突（`GPT-2 Small` 実測）**: `Module_POS` と `Module_GENDER` が同一出力ペア `{" alpha", " beta"}` へ書き込むと、状態が衝突する 8/16 問で競合が発生し、`GENDER` 精度が **`100% → 62.5%`**、同時 4 状態復号上限が **`50.0%`** へ崩壊する。互いに素なチャネル割当て＋双直交化が並列合成の必須前提である。
2. **斜交部分空間の非可換拒否（Python + Pure Rust）**: FFN スロット連結は代数的に可換（`commutator_fro_norm = 0.0`, 経験差 $\le 2.3\times 10^{-5}$）である一方、自然回路の斜交部分空間（例：H7 `GPT-2 L8 END`, `commutator_fro_norm = 0.443`）に対して `claims_exact_commutativity = true` を主張する契約は Python・Rust 双方で **`OVERCLAIMED_EXACT_COMMUTATIVITY_FOR_OBLIQUE_SUBSPACES`** により拒否される。
3. **152k 語彙 SwiGLU 多分岐 OOD 散文トレードオフ**: `GPT-2 → Qwen2.5-0.5B` では未見 16 問の 4 状態並列・4 状態連言 Top-1 がともに **`100%`**・不変集合 $I$ 逆転 **`0/6`** に到達した一方、未見散文 `OOD_EN_PROSE` の `ΔPPL` は `+0.69`（連言）〜`+2.43`（並列）となり、厳格な `<= 0.05` 契約を超過した。4 本の無バイアス SwiGLU ゲート円錐（$w_{\text{dom}} \pm a_1 w_1 \pm a_2 w_2$）が未知散文のごく一部のトークンで負円錐から僅かに飛び出す現象であり、今後は負例カバレッジ拡張または 2 段零レールゲートによる厳格抑制が課題となる。
4. **小型モデル（135M）の変数別容量天井**: `SmolLM2-135M` は `SUBJECT_GENDER` を `100%` 線形分離できる一方、`IO_POSITION` は未見第 6 テンプレートで `50%` に留まり、アーキテクチャではなく表現容量による変数別限界を示した。

---

## 3. 再現コマンドと証拠台帳

すべての成果物・凍結 JSON ダイジェスト・Lean 4 `139/139`・Paletta 6 経路×2 ケースは [`examples/paletta/evidence_summary.json`](../../examples/paletta/evidence_summary.json) に暗号結合されている。

```powershell
# 1. Lean 4 形式検証（139/139 宣言・27 反例・sorryAx ゼロ）
python experiments/formal_verification/run_audit.py

# 2. Rust 双方向コンパイラ・二層標準形・HI-SISM・Pure Rust S2 純度ゲート全テスト
cargo test --release --manifest-path experiments/bidirectional_compiler/Cargo.toml

# 3. Python 全単体テスト（オフライン CI 互換：モデル重み不要）
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v

# 4. Track B 実チェックポイント再現（純 NumPy CPU, ~4 分）
python experiments/model_semantic_ir/run_cycle2_compositional_s2_transfer.py
```
