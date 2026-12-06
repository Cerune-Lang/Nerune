# モデル意味論のブラインド自動発見監査（仮説 H9・H9b・H10・壁 1：ラベルゼロ部位特定・2 軸因果分離・反復不要多段ブリッジ自動発見）

[ドキュメント案内](../README.md) | [共通 Model Semantic IR](../specs/common-model-semantic-ir.ja.md) | [H7 意味合成則監査](semantics-compositionality-h7.ja.md) | [H8 多段推論監査](semantics-multihop-h8.ja.md) | [基礎理論（柱 1〜4）](../foundational-theory.ja.md)

本レポートは、H5〜H8 で残っていた **壁 1（人間の事前変数仮説・ラベルを一切与えない自動因果変数発見）** に対し、Read-Only の学習済み 2 モデル（`openai-community/gpt2`・`Qwen/Qwen2.5-0.5B`）上で **ラベルゼロ部位自動特定 → ラベルゼロ 2 軸因果分離 → 共通 IR 署名付き S2 契約の自動生成・検証** までを一貫実行した実測記録である。

- 実装・観測記録・テスト:
  - H9 単一テンプレート実測・観測記録: [`semantics_h9_blind_discovery.py`](../../experiments/model_semantic_ir/semantics_h9_blind_discovery.py) / [`observations_semantics_h9_blind_discovery.json`](../../experiments/model_semantic_ir/observations_semantics_h9_blind_discovery.json)
  - H9b 異長 5 テンプレート実測・観測記録: [`semantics_h9b_multitemplate_rayleigh_pca.py`](../../experiments/model_semantic_ir/semantics_h9b_multitemplate_rayleigh_pca.py) / [`observations_semantics_h9b_multitemplate.json`](../../experiments/model_semantic_ir/observations_semantics_h9b_multitemplate.json)
  - H10 反復トークン不要・多段ブリッジ自動発見実測・観測記録: [`semantics_h10_blind_multihop_bridge.py`](../../experiments/model_semantic_ir/semantics_h10_blind_multihop_bridge.py) / [`observations_semantics_h10_blind_multihop_bridge.json`](../../experiments/model_semantic_ir/observations_semantics_h10_blind_multihop_bridge.json)
  - 閉ループ・ブラインド意味コンパイラ（発見→S2 IR→保存オーバーレイ自動コンパイル）: [`blind_semantic_compiler.py`](../../experiments/model_semantic_ir/blind_semantic_compiler.py) / [`observations_blind_semantic_compiler.json`](../../experiments/model_semantic_ir/observations_blind_semantic_compiler.json) / [`nerune_overlay_cli.py`](../../experiments/model_semantic_ir/nerune_overlay_cli.py) (`build-blind-hybrid`)
  - 単体テスト: [`test_semantics_h9_blind_discovery.py`](../../experiments/model_semantic_ir/test_semantics_h9_blind_discovery.py) / [`test_semantics_h10_blind_multihop_bridge.py`](../../experiments/model_semantic_ir/test_semantics_h10_blind_multihop_bridge.py) / [`test_blind_semantic_compiler.py`](../../experiments/model_semantic_ir/test_blind_semantic_compiler.py)
  - Lean 4 代数補題: [`FoundationalBounds.lean`](../../experiments/formal_verification/NeruneVerify/FoundationalBounds.lean)（`rayleigh_causal_vs_nuisance_cross_bound`・`novel_compositional_flip_witness`、依存公理なし・`sorryAx` ゼロ）

### 既知の数学道具と本実測の切り分け

一般化レイリー商（$\Sigma_{\text{causal}} u = \lambda (\Sigma_{\text{nuisance}} + \varepsilon I) u$）と PCA は既知の線形代数手法である。本監査の役割は、**変数名もペア対応も一切秘匿したシャッフル済み 24 文のみを入力として、(1) 文脈内自己ルーティング指標により具体語コピー部位を自動棄却して抽象ボトルネック部位を特定できること、(2) 高因果ペアと低因果ペアのレイリー商が「主切替変数 $V_1$」を、直交補空間 PCA が「高分散副変数 $V_2$」を相補的に分離すること（両モデルで非対角混入 `< 0.5%`）、および (3) 有限サンプルでの傾き限界（バイアス・分散トレードオフ）を含めて共通 IR 契約へ自動出力できること** を実測で確定することにある。

---

## 0. 全体サマリー

| 段階 | 入力（厳密ブラインド） | GPT-2 Small | Qwen2.5-0.5B | 確定した知見・限界 |
| --- | --- | --- | --- | --- |
| **Stage 1: ラベルゼロ部位自動特定** | 未ラベル 24 文、24〜28 候補 `(layer, pos)` | 1 位 **`(L6, S2)`** (`+0.333`, copy `0%`)、2 位 **`(L8, END)`** (`+0.250`)。`NAME_1/2` (`-0.67〜-0.42`)・`L11 END` (`-0.92`) を自動棄却 | 1 位 **`(L13, S2)`** (`+0.500`, copy `0%`)、2 位 **`(L19, END)`** (`+0.167`)。`NAME_1/2` (`-0.75〜-0.33`)・`L22 END` (`-0.83`) を自動棄却 | 事前仮説ゼロで両モデルの抽象ボトルネック部位を 1 位・2 位として完全回収。 |
| **Stage 2: 2 軸ブラインド分離** | 特定部位での未ラベル 96 ペア反事実 KL のみ | **Axis 0** (`Rayleigh`): `POS` `0.694` / `GEN` **`0.0003`**<br>**Axis 1** (`PCA_perp`): `POS` **`0.0003`** / `GEN` `0.787` | **Axis 0** (`Rayleigh`): `POS` `0.801` / `GEN` **`0.0048`**<br>**Axis 1** (`PCA_perp`): `POS` **`0.0029`** / `GEN` `0.899` | ラベルゼロで両モデルとも `Axis 0 ≈ U_POS`、`Axis 1 ≈ U_GENDER` を非対角 `< 0.5%` で自動分離（レイリー第 1 固有値は第 2 固有値の `3.7×〜9.1×`）。 |
| **Stage 3: 未見 4 ペア（24 通り）IIA & S2 契約自動生成** | 開封済み未見評価ペア | `Rayleigh r=2`: `0.0%`、`PCA r=2`: `0.0%` → **`Disentangled r=4`: `41.7%`**（`Top-1 41.7%`、オラクル `79.2%`、ランダム `0.0%`）。S2 契約 Verifier **合格** | **`Raw PCA r=2`: `87.5%`**（オラクル `83.3%` 超え、`joint` 捕捉 `94.8%`）、`Disentangled r=2`: **`50.0%`**（ランダム `0.0%`）。S2 契約 Verifier **合格** | **バイアス・分散トレードオフ**: Rayleigh は軸選択性で優れる（GPT-2 で PCA が `0.88%` しか拾えない `POS` を `69.4%` 発見）が、少数 24 文では `26°〜34°` の有限サンプル傾きが残る。 |

---

## 1. Stage 1：ラベルゼロ部位特定（文脈内自己ルーティング指標）

シャッフル済み未ラベル 24 文から無作為 12 ペア $(x_i, x_j)$ を選び、各候補部位 `(layer, pos)` で $h_\ell(\text{pos}; x_j) \to x_i$ 置換を行った。変数の意味を知らないまま、次のラベルゼロ指標のみを計算する。

- `self_routing_flip_rate`: 出力が元予測から、**自文脈 $x_i$ のトークン集合内に元々存在する別トークン**（かつ $x_j$ 固有でない語）へ反転した割合。
- `source_copy_leak_rate`: 出力がソース文 $x_j$ 固有のトークンへ入れ替わった割合（具体語コピー）。
- `abstract_routing_score = self_routing_flip_rate - source_copy_leak_rate`。

| モデル | 表面入力 `NAME_1 / NAME_2` | 抽象上流 `S2` ピーク | 抽象下流 `END` ピーク | 終盤具体名書込後 `END` |
| --- | ---: | ---: | ---: | ---: |
| **GPT-2 Small** | `L0..L8`: `-0.667 〜 -0.417` | **`L6 S2`: `+0.333`**（1 位、leak `0%`） | **`L8 END`: `+0.250`**（2 位、leak `0%`） | `L9`: `-0.417` → `L11`: **`-0.917`** |
| **Qwen2.5-0.5B** | `L0..L19`: `-0.750 〜 -0.333` | **`L13 S2`: `+0.500`**（1 位、leak `0%`） | **`L19 END`: `+0.167`**（2 位、leak `0%`） | `L22`: **`-0.833`**（leak `83.3%`） |

単なる KL 大きさだけを見ると `L0 NAME_1` や終盤 `L11/L22 END` が最大になるが、`abstract_routing_score` により「具体語をそのままコピーする部位」と「文脈内の抽象ポインタを切り替える部位」がラベルゼロで完全に分離された。

---

## 2. Stage 2 & 3：因果対照レイリー商 + 直交補空間 PCA による 2 軸ブラインド分離

特定した部位（GPT-2 `(L6, S2)`・Qwen2.5 `(L13, S2)`）で未ラベル 96 ペアのスワップ結果を盲目的に高因果群（自己ルーティング反転）と低因果群（非反転・下位 35% KL）へ分け、以下 3 手法を未見 4 ペア（24 通り）上で事後開封評価した。

1. `blind_causal_rayleigh`: $\Sigma_{\text{causal}} u = \lambda (\Sigma_{\text{nuisance}} + \varepsilon I) u$ の上位固有ベクトル。
2. `blind_raw_pca`: 中心化活性 $H$ の通常の PCA。
3. `blind_disentangled_rayleigh_plus_pca`: 第 1 軸に Rayleigh 最大固有ベクトル $u_1$、第 2 軸以降に $(I - u_1 u_1^\top)(H - \bar{H})$ の PCA 主軸を採る 2 役割合成基底。

### 2.1 軸別ブラインド分離行列（隠蔽していた正解 `U_POS`, `U_GENDER` との $\cos^2$）

| モデル（自動発見部位） | ブラインド抽出軸（ラベルゼロ） | 正解 `U_POS` との $\cos^2$ | 正解 `U_GENDER` との $\cos^2$ |
| --- | --- | ---: | ---: |
| **GPT-2 Small** (`L6, S2`) | **Axis 0** (`Rayleigh top-1`, $\lambda_1 = 16.16$ vs $\lambda_2 = 4.41$) | **`0.6943`** ($|\cos|=0.833$) | **`0.0003`** |
| | **Axis 1** (`PCA_perp top-1`) | **`0.0003`** | **`0.7870`** ($|\cos|=0.887$) |
| **Qwen2.5-0.5B** (`L13, S2`) | **Axis 0** (`Rayleigh top-1`, $\lambda_1 = 44.83$ vs $\lambda_2 = 4.91$) | **`0.8009`** ($|\cos|=0.895$) | **`0.0048`** |
| | **Axis 1** (`PCA_perp top-1`) | **`0.0029`** | **`0.8988`** ($|\cos|=0.948$) |

- **なぜ相補分離が起きるのか**（Lean 4 `rayleigh_causal_vs_nuisance_cross_bound` に対応）: 出力反転を引き起こす主切替軸（`U_POS`）は低因果ペア群（$\Sigma_{\text{nuisance}}$）ではほぼゼロ分散であるためレイリー商が急増する。一方、単独では出力を反転させない高分散の副変数（`U_GENDER`）は低因果ペア群にも大きく含まれるためレイリー商の分母で自動抑圧され、逆に $u_1$ 直交補空間の最大分散軸（`PCA_perp`）として分離浮上する。

### 2.2 未見 4 ペア（24 通り）での因果 IIA 比較と限界

| モデル（自動発見部位） | 手法（ランク） | `IIA_pair` | `IIA_top1` | `gt_pos1` 捕捉 | `gt_gen1` 捕捉 | `gt_joint2` 捕捉 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **GPT-2 Small** (`L6, S2`) | `blind_causal_rayleigh` (`r=2`) | `0.000` | `0.000` | `72.2%` | `1.1%` | `36.7%` |
| | `blind_raw_pca` (`r=2`) | `0.000` | `0.000` | `0.9%` | `96.9%` | `48.7%` |
| | **`blind_disentangled`** (`r=2` / `r=4`) | `0.167` / **`0.417`** | `0.167` / **`0.417`** | `69.5%` / `69.9%` | `78.7%` / `98.3%` | `74.1%` / **`84.0%`** |
| | 教師ありオラクル (`r=2`) / ランダム (`r=2`) | `0.792` / `0.000` | `0.750` / `0.000` | `100%` | `100%` | `100%` |
| **Qwen2.5-0.5B** (`L13, S2`) | `blind_causal_rayleigh` (`r=2`) | `0.375` | `0.208` | `82.8%` | `6.1%` | `44.5%` |
| | **`blind_raw_pca`** (`r=2`) | **`0.875`** | **`0.458`** | **`99.7%`** | **`89.9%`** | **`94.8%`** |
| | **`blind_disentangled`** (`r=2`) | **`0.500`** | `0.250` | `80.4%` | `90.4%` | `85.4%` |
| | 教師ありオラクル (`r=2`) / ランダム (`r=2`) | `0.833` / `0.000` | `0.375` / `0.000` | `100%` | `100%` | `100%` |

- **共通 IR 契約の自動生成・検証**: 両モデルとも Stage 3 で自動生成した `s2_approx_abstraction_contract`（SHA-256 署名付き・実測 IIA と非ゼロ残差 $\rho$ をそのまま明記）が `common_semantic_ir.verify_common_ir_document(...)` を通過することを確認した。
- **H9 単体で残った 2 課題（→ 以下の Section 3・H9b で解消検証）**: (1) 未ラベル 24 文での全次元レイリー商推定では `Axis 0` に `26°〜34°`（$\cos^2 = 0.69〜0.80$）の有限サンプル傾きが残る、(2) 同一テンプレート・固定長を前提としており、任意長の異種文が混在する一般コーパスでの位置対応づけが未検証であった。

---

## 3. H9b 追試：異長 5 テンプレート一般コーパス対応 & Rayleigh 選択 PCA／打ち切り Rayleigh

H9 の 2 つの境界を同時に崩すため、**語長 `12, 14, 18`・`S2` 位置 `7, 9, 13` が混在する 5 種類の異テンプレート（無ラベル 40 文、テンプレート ID・ラベル・ストップワード辞書すべてゼロ）** を入力とし、**完全未見の第 6 テンプレート（語長 `13`, `S2` 位置 `8`）かつ完全未見の 4 名前ペア（24 通り）** へのゼロショット転移を実測した（[`semantics_h9b_multitemplate_rayleigh_pca.py`](../../experiments/model_semantic_ir/semantics_h9b_multitemplate_rayleigh_pca.py)）。

### 3.1 導入した 3 つのラベルゼロ機構

1. **IDF 希少反復トークン役割推定（ストップワード辞書ゼロ）**: 各文内で 2 回以上出現するトークン集合のうち、コーパス文書頻度 `doc_freq` が最小（最高 IDF）のトークンを自動選択し、`RARE_DUP_1` / `RARE_DUP_2` / `END` の 3 役割へ写像する（機能語 `" the"` / `" to"` の反復を自動スキップ）。結果、両モデルとも全 40 文で **`RARE_DUP_2` 位置一致率 `100.0%`（40/40）** を達成。
2. **Stage 1b（ラベルゼロ低ランク・ボトルネック検証）**: 全次元置換（Stage 1）だけでは、Qwen2.5 のように **低ランク圧縮が完了する 1 層手前の層（`L12 RARE_DUP_2`：全次元スコア `0.500` だが `r=2` ではオラクルすら `0.125` しか効かない）** が高スコアを取る罠がある。そこで上位 3 候補に対し、**無ラベル学習対の検証分割（テスト未使用・ラベルゼロ）** 上でブラインド低ランク部分空間（`r=2, 4`）による自己ルーティング成立度を比較し、真の低ランク抽象ボトルネックを自動選定する。
3. **有限サンプル傾きを抑える 2 手法**:
   - `blind_rayleigh_ranked_pca`: 上位 $M=12$ 本の PCA 固有ベクトル $v_k$ に対し 1 次元スカラーレイリー比 $R(v_k)$ で並べ替える（小固有値の逆行列を取らないため傾きゼロ）。
   - `blind_truncated_rayleigh`: 上位 $M=10$ の PCA 部分空間内に限定して正則化付き一般化レイリー商を解く（テール固有値の過学習を遮断しつつ部分空間内回転を許容）。

### 3.2 Stage 1b による低ランク・ボトルネック自動選定（完全ラベルゼロ）

| モデル | Stage 1 全次元 1 位 | Stage 1b 上位 3 候補の無ラベル低ランク検証（`r=2` / `r=4` / 平均） | 最終選定部位 |
| --- | --- | --- | --- |
| **GPT-2 Small** | `L8 END` (`0.333`) | **`L8 END`**: `0.208 / 0.292` (**`0.250`**)<br>`L6 RARE_DUP_2`: `0.000 / 0.042` (`0.021`)<br>`L6 END`: `0.208 / 0.208` (`0.208`) | **`(L8, END)`** |
| **Qwen2.5-0.5B** | `L12 RARE_DUP_2` (`0.500`) | `L12 RARE_DUP_2`: `0.042 / 0.083` (`0.062` → 高ランク前段階として棄却)<br>**`L13 RARE_DUP_2`**: `0.125 / 0.125` (**`0.125`**)<br>`L6 RARE_DUP_2`: `0.000 / 0.042` (`0.021`) | **`(L13, RARE_DUP_2)`** |

全次元スワップでは Qwen2.5 `L12`（圧縮前）が `L13` を上回ったが、ラベルゼロの Stage 1b 低ランク検証によって両モデルの真の低ランク抽象ボトルネック（GPT-2 `L8 END`・Qwen2.5 `L13 RARE_DUP_2`）が 100% ブラインドで選定された。

### 3.3 完全未見第 6 テンプレート × 完全未見 4 名前ペア（24 通り）ゼロショット転移

全手法で `source_copy_leak (src_beats_pair) = 0.0%`、ランダム基底 `IIA = 0.000`。

| モデル（自動選定部位） | 手法 | `r=2` `IIA_pair` / `Top-1` (`pos1` / `joint2`) | `r=4` `IIA_pair` / `Top-1` (`pos1` / `joint2`) |
| --- | --- | --- | --- |
| **GPT-2 Small** (`L8, END`) | `blind_raw_pca` | `0.000 / 0.000` (`0.017 / 0.009`) | `0.000 / 0.000` (`0.063 / 0.033`) |
| | `blind_full_rayleigh`（H9 方式） | `0.000 / 0.000` (`0.112 / 0.066`) | `0.000 / 0.000` (`0.149 / 0.100`) |
| | **`blind_rayleigh_ranked_pca`** | **`0.583 / 0.500`** (`0.874 / 0.470`) | **`0.667 / 0.542`** (`0.890 / 0.479`) |
| | **`blind_truncated_rayleigh`** | `0.000 / 0.000` (`0.611 / 0.372`) | **`0.667 / 0.667`**（`0.851 / 0.769`、**オラクル Top-1 同等**） |
| | 教師ありオラクル (`r=2`) | `0.875 / 0.667` (`1.000 / 1.000`) | — |
| **Qwen2.5-0.5B** (`L13, RARE_DUP_2`) | `blind_raw_pca` | `0.000 / 0.000` (`0.310 / 0.612`) | `0.750 / 0.750` (`0.991 / 0.962`) |
| | `blind_full_rayleigh`（H9 方式） | `0.000 / 0.000` (`0.308 / 0.165`) | `0.000 / 0.000` (`0.330 / 0.188`) |
| | **`blind_rayleigh_ranked_pca`** | **`0.333 / 0.333`** (`0.685 / 0.773`) | **`0.792 / 0.667`**（`0.990 / 0.959`、**オラクル pair IIA と完全一致**） |
| | **`blind_truncated_rayleigh`** | **`0.500 / 0.500`**（`0.934 / 0.795`、`POS` 傾き **`14.8°`**） | `0.500 / 0.500` (`0.942 / 0.814`) |
| | 教師ありオラクル (`r=2`) | `0.792 / 0.708` (`1.000 / 1.000`) | — |

- **明確な帰結とトレードオフ**:
  1. **異テンプレート環境での `raw_pca` 崩壊と `full_rayleigh` 崩壊の同時克服**: 5 テンプレート混在では構文分散が PCA 上位を占有するため、両モデルとも `r=2` で `blind_raw_pca` が `0.000` に崩壊し（GPT-2 は `r=4` でも `0.000`）、全次元 `blind_full_rayleigh` も有限サンプル傾きにより両モデル全ランクで `0.000` に崩壊した。これに対し、`blind_rayleigh_ranked_pca` と `blind_truncated_rayleigh` は **`r=2` で即座に非自明転移（GPT-2 `0.583`・Qwen2.5 `0.500`、`POS` 傾き `14.8°`）** を達成し、**`r=4` で完全未見第 6 テンプレート上に教師ありオラクル級（GPT-2 `Top-1 0.667 = オラクル Top-1`、Qwen2.5 `pair 0.792 = オラクル pair`・`joint` 捕捉 `95.9%`）** のゼロショット転移を実証した。
  2. **2 手法の相補性**: 自然 PCA 軸が因果軸にほぼ揃う Qwen2.5 `L13` では回転なしの `blind_rayleigh_ranked_pca (r=4)` が最良（`0.792`）である一方、構文分散と因果軸が斜交する GPT-2 `L8 END` では部分空間内回転を許す `blind_truncated_rayleigh (r=4)` が `GENDER` 軸も回収（`0.710` vs `0.134`）して `Top-1 0.667` に到達した。
  3. **H9b で残った境界（→ 以下の Section 4・H10 で解消検証）**: IDF 希少反復トークン検出は「文内で反復出現する構造（照応・IOI 型）」にはラベルゼロで 100% 機能するが、反復を含まない自由形式タスク（H8 のような単一出現エンティティからの多段推論）には適用できなかった。
  4. **共通 IR 契約**: 両モデルとも `emitted_s2_contract_verified = true`（SHA-256 署名検証・`source_leak = 0.0`・`random_control = 0.0` 合格）。

---

## 4. H10 追試：反復トークン不要の自由形式コーパスからの多段ブリッジ $g(f(x))$ ブラインド自動発見

H9b で残った「反復トークン依存」を完全に外すため、**エンティティが各文に 1 度しか出現せず、正解トークンも入力文中に一切含まれない自由形式コーパス**（6 エンティティ × 異長 4 テンプレート〔語長 `6, 8, 9, 11`、エンティティ位置 `1, 3, 7, 8`〕× 2 下流関係〔言語・通貨〕× 2 ホップ深さ〔2-hop 都市・1-hop 国〕の無ラベル 24 文）から、ラベル・テンプレート ID・タスク ID・ストップワード辞書すべてゼロで多段ブリッジ $g(f(x))$ を自動発見した（[`semantics_h10_blind_multihop_bridge.py`](../../experiments/model_semantic_ir/semantics_h10_blind_multihop_bridge.py)）。

### 4.1 導入した 3 つの反復不要・ラベルゼロ機構

1. **反復不要 IDF 役割推定（`MAX_IDF` vs `SECOND_IDF` / `LOW_IDF` / `END`）**: 文内反復を一切要求せず、コーパス文書頻度 `doc_freq` 最小の非末尾トークンを `MAX_IDF` として抽出（両モデルで全 24 文のエンティティ位置一致 **`100.0%`**）。
2. **新規合成反転スコア `novel_comp_flip_rate`（Lean 4 `novel_compositional_flip_witness`）**: 無ラベル対 $(x_i, x_j)$（$y_i \neq y_j$）の置換出力 $\hat{y}$ が $\hat{y} \neq y_i \land \hat{y} \neq y_j \land \hat{y} \in \mathcal{Y}_{\text{corpus}}$ を満たす割合を測定する。Lean 4 定理の通り、これが成立するには異なる下流演算子 $g_i \neq g_j$ と異なる潜在引数 $z_i \neq z_j$ の両方が必須となるため、**終盤 `END` の出力直接コピー（$\hat{y} = y_j$）は `0.0%` へ自動棄却**される。さらに、引数部位 $f(x)$（`MAX_IDF`）は異関係・同関係の両方を切り替える（高 `valid_corpus_flip_rate`）のに対し、中盤 `END` の関係演算子部位 $g$ は異関係ペアのみを切り替える差から、$f(x)$・$g$・終盤読出の 3 領域がラベルゼロで分離される。
3. **因果介入プロファイルによる異表層等価クラスタリング & `merge_gap` 層分離**: 活性層上で多様な無ラベルプローブ 6 文へ置換した出力分布間の対称 Jensen-Shannon 距離により、**表層トークンが異なる対（例：`Paris` と `France`、`Tokyo` と `Japan`）の潜在等価クラスをラベルゼロでクラスタリング**し、全層 $\ell = 0 \dots L-1$ の中心化余弦ギャップ `merge_gap` から Hop-1 収束層 `L_bridge` を自動選定する。さらに未見エンティティでの全次元ブリッジ IIA と訓練 rank-4 SVD IIA の落差（$\ge 0.40$）から、共通 IR の `S2VariableKind` を自動で `open_vocab_entity_bridge` へ分類・署名出力する。

### 4.2 実測結果（GPT-2 Small・Qwen2.5-0.5B）

| 段階・指標（すべてラベルゼロ／Stage 3 のみ事後開封） | GPT-2 Small | Qwen2.5-0.5B |
| --- | ---: | ---: |
| 反復不要 `MAX_IDF` エンティティ位置一致率（語長 `6, 8, 9, 11`・位置 `1, 3, 7, 8`） | **`100.0%`** (`24/24`) | **`100.0%`** (`24/24`) |
| Stage 1 自動発見：引数ブリッジ部位 $f(x)$（`novel_comp` / `valid_flip`） | **`MAX_IDF`** (`0.500` / 活性 `L0..L8`) | **`MAX_IDF`** (`0.583` / `0.958`、活性 `L0..L19`) |
| Stage 1 副次発見：関係演算子部位 $g$（中盤 `END` の `novel_comp`） | `L9 END` (`0.208`) | **`L16 END`** (`0.583`、`direct_copy = 0.042`) |
| Stage 1 自動棄却：終盤出力読出（`L11 / L23 END`：`direct_copy` / `novel_comp`） | `1.000` / **`0.000`** | `1.000` / **`0.000`** |
| Stage 2 異表層因果等価クラスタリング（`City <-> Country` 最近傍一致率 / Pairwise F1） | **`100.0%`** / **`0.957`** | **`100.0%`** / **`0.979`** |
| Stage 2 自動選定ブリッジ層 `L_bridge`（`L0 merge_gap` → `L_bridge merge_gap`） | `L0` (`0.495` → 差分 `0.000`) | **`L4`**（`0.302` → **`0.384`**、`L3→L4` 急跳躍 **`+0.154`**） |
| Stage 3A 完全未見 4 エンティティ（1-hop 国→2-hop 都市言語）：全次元 `IIA_pair` / `Top-1` | **`1.000`** / `0.500` | **`1.000`** / **`1.000`** (`12/12`) |
| Stage 3A 対照：訓練 6 国 `rank-4 SVD` / ランダム `r=4` | **`0.000`** / **`0.000`** | **`0.000`** / **`0.000`** |
| Stage 3B 完全未見第 5 テンプレート（4 異通貨 `yen/pound/rub/euro`）：全次元 `IIA_pair` / `Top-1` | **`1.000`** / **`1.000`** (`12/12`) | **`1.000`** / **`1.000`** (`12/12`) |
| 自動判定 `S2VariableKind` & 共通 IR v0.2.0 署名付き S2 契約検証 | **`open_vocab_entity_bridge`** / **合格** | **`open_vocab_entity_bridge`** / **合格** |

- **確定した知見と正直なアーキテクチャ差**:
  1. **反復ゼロ・ラベルゼロでの $g(f(x))$ 3 領域分離と 100% 異表層等価クラスタリング**: 両モデルとも `MAX_IDF` 一致 `100%`・異表層因果等価性 `100%`（F1 `0.957 / 0.979`）・終盤 `END` の直接コピー自動棄却（`novel_comp = 0.000`）・完全未見 4 エンティティ＆未見第 5 テンプレートへのゼロショット転移 `100%`（訓練 rank-4 SVD `0.0%` との差から自動で `open_vocab_entity_bridge` 契約を署名出力）を達成した。
  2. **Qwen2.5 における 3 段構造の鮮明な自動分離**: Qwen2.5 では `L3` (`0.231`) → **`L4` (`0.384`)** の鋭い `merge_gap` 跳躍により Hop-1 潜在国ブリッジ層 `L4` が `L0`（`0.302`）から明確に分離され、さらに中盤 **`L16 END`**（関係演算子 $g$、`novel = 0.583, copy = 0.042`）と終盤 **`L21..L23 END`**（最終出力コピー、`novel = 0.000, copy = 0.958..1.000`）の 3 領域が一括分離された。
  3. **GPT-2 Small の正直な境界（`L0` 選定）**: GPT-2 Small では静的トークン埋め込み段階（`L0`）ですでに `Paris` と `France` の中心化余弦が高く（`merge_gap = 0.495`）、`L1..L8` で異テンプレート左文脈の混入がそれを上回って `merge_gap` が単調減少（`0.495 → 0.194`）するため、無制約 `merge_gap` は `L0` を選定した（未見転移は `L0` でも `1.000` 成立するが、表層語置換と潜在 Hop-1 統合層の区別には左文脈のテンプレート平均除去が必要になる）。

---

## 5. 閉ループ統合：ラベルゼロ発見 → Common Semantic IR v0.2.0 → 非破壊保存オーバーレイ自動コンパイル

H9b で自動発見した自然因果変数と、H7 Part 2 の Read-Only ハイブリッド回路合成を 1 本の自動パイプライン（[`blind_semantic_compiler.py`](../../experiments/model_semantic_ir/blind_semantic_compiler.py) / CLI `nerune_overlay_cli.py build-blind-hybrid`）へ統合し、**無ラベル 5 テンプレート（40 文）のみを入力として、保存オーバーレイ（`nerune-circuit-overlay-v1`、`+2` FFN ユニット）をディスク出力 → `load_overlay_bundle` で厳格再読込 → 完全未見第 6 テンプレート・未見名前ペアでの閉ループ検証** までを両モデルで一貫実行した。

### 5.1 パイプライン構成（完全ラベルゼロ）

1. **Stage 1 & 1b（自動部位・低ランクボトルネック特定）**: H9b と同一手順で GPT-2 `L8 END`・Qwen2.5 `L13 RARE_DUP_2` を選定。
2. **Stage 2（符号付き因果グラフ・スペクトル 2 分割 ＋ `v1` 重み付き幾何補完）**: 高因果対（`-1`）と低因果対（`+1`）の符号付き因果隣接行列の最大固有ベクトル $v_1$ を用い、さらに孤立ノードを重み 0 とする `v1` 重み付き幾何補完 $(H - \bar{H})^\top v_1$ によって全 40 文を潜在状態 $\hat{z} \in \{0, 1\}$ へラベルゼロ分割。
3. **Stage 3（デカップリング・ドメイン＋散文白色化状態ゲートによる保存オーバーレイ生成）**: 5 テンプレート全体 vs 散文を分けるドメインゲート $w_{\text{dom}}$ と、散文共分散 $(I + \beta \Sigma_{\text{neg}})^{-1}(\mu(\hat{z}=0) - \mu(\hat{z}=1))$ で白色化したテンプレート不変状態軸 $w_{\text{pos}}$ を分離合成し、GPT-2 `L11`（GELU 2 ユニット、`+0.0022%` パラメータ）・Qwen2.5 `L23`（無バイアス斉次 SwiGLU 2 ユニット）をコンパイル。`overlay_manifest.json`・`added_ffn_slots.npz`・`neir_v2_circuit.neir` および署名付き Common Semantic IR v0.2.0 契約 2 種（`s2_discovered_contract.json`, `s2_composition_contract.json`）を SHA-256 拘束で保存。
4. **Stage 4（ディスク厳格再読込・閉ループ因果ステアリング・安全性監査）**: ディスクから `load_overlay_bundle` で再読込後、未見第 6 テンプレート上でのクリーン発火・上流ブラインド介入による下流オーバーレイ反転（`alpha <-> beta`）・不変集合 $I$（全語彙 L1 確率誤差）・未見散文 $\Delta\text{PPL}$・可逆アンリンク・因果アブレーション・NEIR v2 数値一致を一括検証。

### 5.2 閉ループ実測結果（GPT-2 Small・Qwen2.5-0.5B）

| 検証項目（すべてディスク再読込後の実測） | GPT-2 Small (`L8 END → L11`) | Qwen2.5-0.5B (`L13 RARE_DUP_2 → L23`) |
| --- | ---: | ---: |
| Stage 2 ラベルゼロ状態分割 $\hat{z}$ 純度（5 テンプレート 40 文） | **`85.0%`** (`34/40`) | **`100.0%`** (`40/40`) |
| 未見第 6 テンプレート × 未見名前ペア クリーン二択 / Top-1 | **`1.000`** / `0.750` (`6/8`) | **`1.000`** / **`1.000`** (`8/8`) |
| **閉ループ上流ブラインド介入 → 下流オーバーレイ反転**（`pair` / `Top-1`） | **`0.958`** (`23/24`) / `0.542` | **`1.000`** (`24/24`) / **`1.000`** (`24/24`) |
| 同ランク ランダム上流介入対照（`pair` / `Top-1`） | **`0.000`** / **`0.000`** | **`0.000`** / **`0.000`** |
| 不変集合 $I$ Top-1 反転数 / 全語彙 L1 確率誤差最大値 | **`0 / 6`** / **`0.000000`** | **`0 / 6`** / **`0.001600`** |
| 未見英語散文 `OOD_EN_PROSE` $\Delta\text{PPL}$ | **`0.000000`** | `+1.296`（ベース `~55.4` に対し `+2.3%`） |
| 可逆アンリンク差 / 因果アブレーション差 / NEIR v2 最大差 | `0.0` / `0.0` / `2.7e-5` | `0.0` / `0.0` / `5.0e-6` |
| SHA-256 署名・S2 契約 2 種検証 / `strict_exact_equivalence` | **全合格** / `false`（分布未検証） | **全合格** / `false`（分布未検証） |

- **正直なアーキテクチャ対比**: GPT-2（明示バイアス付き GELU）は散文に対するハードな `-6.8` ゼロ遮断壁により **不変集合 L1 誤差 `0.000`・未見散文 $\Delta\text{PPL} = 0.000$** を達成しつつ未見第 6 テンプレートへの閉ループステアリング **`95.8%`**（ランダム `0%`）を記録した。一方 Qwen2.5（無バイアス斉次 SwiGLU）は **分割純度 `100%`・未見クリーン `100%`・閉ループステアリング `100% / Top-1 100%`（ランダム `0%`）・不変集合反転 `0`** を達成した反面、5 種の多様な `" to"` 構文をバイアスなし錐で包む代償として未見散文に `+1.296` の軽微な $\Delta\text{PPL}$ トレードオフが残る。

### 5.3 H10 反復トークン不要・開語彙多段ブリッジ閉ループコンパイラ（`blind_multihop_compiler.py`）

H9b の有限 2 値変数（`IO_POSITION`）を超え、**反復トークンなし・開語彙エンティティ中間ブリッジ（`open_vocab_entity_bridge`）** に対しても「無ラベル多段発見 → 連結成分クラスタリング → 署名付き S2 契約 → Read-Only 6 クラスオーバーレイ保存 → ディスク再読込＆異ホップ上流ステアリング → Pure Rust `nerune-neir verify-overlay` 監査」までを一気通貫統合した（[`blind_multihop_compiler.py`](../../experiments/model_semantic_ir/blind_multihop_compiler.py)・観測記録 [`observations_blind_multihop_compiler.json`](../../experiments/model_semantic_ir/observations_blind_multihop_compiler.json)・CLI `nerune_overlay_cli.py build-blind-h10`）。

| 検証項目（すべてディスク再読込後の実測） | GPT-2 Small (`L1 MAX_IDF → L11`) | Qwen2.5-0.5B (`L4 MAX_IDF → L23`) |
| --- | ---: | ---: |
| Stage 2 連結成分クラスタ数 / ARI・純度（ラベルゼロ） | **`6`** / **`1.000`**（`100%`） | **`6`** / **`1.000`**（`100%`） |
| 自動判定 `S2VariableKind`（未見 4 エンティティ全次元 vs 低ランク） | **`open_vocab_entity_bridge`** | **`open_vocab_entity_bridge`** |
| 追加回路（Read-Only ベース不変） | `+6` GELU (`+9,222`, `+0.0067%`) | `+6` 無バイアス SwiGLU (`+16,128`, `+0.0033%`) |
| 混合 4 テンプレート 24 文 6 クラス Top-1 精度 | **`1.000`** (`24/24`) | **`1.000`** (`24/24`) |
| 未見第 5 テンプレート（Currency 2-hop, 13 トークン）6 クラス Top-1 | **`1.000`** (`6/6`) | **`1.000`** (`6/6`) |
| 未見第 6 テンプレート（Language 2-hop, 新語彙構文）6 クラス Top-1 | **`1.000`** (`6/6`) | **`1.000`** (`6/6`) |
| **異ホップ閉ループ上流ブリッジ介入**（1-hop 国 Language → 未見第 5 テンプレ 2-hop 都市 Currency, 30 組）Top-1 / Pair | **`1.000`** (`30/30`) / **`1.000`** | **`1.000`** (`30/30`) / **`1.000`** |
| 同ノルム ランダムベクトル介入対照（30 組）Top-1 | **`0.000`** (`0/30`) | **`0.000`** (`0/30`) |
| 誤部位 `LOW_IDF` 介入対照（30 組）Top-1 | **`0.000`** (`0/30`) | **`0.000`** (`0/30`) |
| 不変集合 $I$（非エンティティ 6 文）Top-1 反転数 / 未見散文 $\Delta\text{PPL}$ | **`0 / 6`** / **`0.00000`** | **`0 / 6`** / **`+0.00096`** |
| 境界プローブ（学習済エンティティ重複 `"The capital of France is"` 反転） | `False`（非発火） | `True`（`France` ブリッジに反応） |
| 可逆アンリンク / 因果アブレーション / NEIR v2 最大差 | `0.0` / `0.0` / `3.6e-6` | `0.0` / `0.0` / `3.6e-6` |
| **Pure Rust `nerune-neir verify-overlay` 独立一括監査** | **合格**（全 SHA-256＋NPZ＋NEIR v2＋S2 2 種） | **合格**（全 SHA-256＋NPZ＋NEIR v2＋S2 2 種） |

- **重要な正直境界（過大主張の防止）**:
  - Qwen2.5 では学習済みエンティティ `"France"` を含む別関係文 `"The capital of France is"` に対して `France` クラス用無バイアス SwiGLU ゲートが発火した一方、非エンティティ不変集合 $I$ の反転は **`0 / 6`**・未見散文 $\Delta\text{PPL} = \mathbf{+0.00096}$ に抑えられている。GPT-2 は明示バイアス付き GELU により同プローブでも非発火（`False`）かつ $\Delta\text{PPL} = \mathbf{0.00000}$ を達成した。
  - コンパイル済み下流タグ（6 ユニット）は発見済み 6 クラスに対する出力であり、未見エンティティ（`Madrid/Spain` 等）に対する零ショット転移は上流自然ブリッジ（`s2_discovered_contract.json` の `full_site_vector`）の責務として明確に分離している。

---

## 6. 再現コマンド

```powershell
# H9 単一テンプレート実測（約 127 秒）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/semantics_h9_blind_discovery.py

# H9b 異長 5 テンプレート + Stage 1b + Rayleigh 選択 PCA 実測（約 148 秒）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/semantics_h9b_multitemplate_rayleigh_pca.py

# H10 反復トークン不要・多段ブリッジ自動発見実測（約 133 秒）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/semantics_h10_blind_multihop_bridge.py

# 閉ループ・ブラインド意味コンパイラ一括実行（H9b 有限変数 / H10 反復なし多段ブリッジ）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/blind_semantic_compiler.py
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/blind_multihop_compiler.py

# CLI からのビルド & Pure Rust 独立監査（nerune-neir verify-overlay）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/nerune_overlay_cli.py build-blind-hybrid --only gpt2
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/nerune_overlay_cli.py build-blind-h10 --only gpt2
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- verify-overlay artifacts/models/Nerune-GPT2-Small-h10-bridge --check-base-weights
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/nerune_overlay_cli.py compare artifacts/models/Nerune-GPT2-Small-blind-hybrid --prompt "Before Mark and Lisa boarded the train, Lisa showed the letter to" --max-new-tokens 1

# 単体テスト（閉ループコンパイラ 2 種 + 共通 IR + H2〜H10）
experiments/model_semantic_ir/.venv/Scripts/python.exe -m unittest experiments/model_semantic_ir/test_blind_semantic_compiler.py experiments/model_semantic_ir/test_blind_multihop_compiler.py experiments/model_semantic_ir/test_common_semantic_ir.py experiments/model_semantic_ir/test_semantics_h2_to_h6.py experiments/model_semantic_ir/test_semantics_h7_compositionality.py experiments/model_semantic_ir/test_semantics_h8_multihop.py experiments/model_semantic_ir/test_semantics_h9_blind_discovery.py experiments/model_semantic_ir/test_semantics_h10_blind_multihop_bridge.py -v

# Lean 4 ビルド & 公理監査（全 105 宣言）
python experiments/formal_verification/run_audit.py
```
