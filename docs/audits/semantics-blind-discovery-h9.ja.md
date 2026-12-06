# モデル意味論のブラインド自動発見監査（仮説 H9・壁 1：ラベルゼロ部位特定・2 軸因果分離・S2 契約自動生成）

[ドキュメント案内](../README.md) | [共通 Model Semantic IR](../specs/common-model-semantic-ir.ja.md) | [H7 意味合成則監査](semantics-compositionality-h7.ja.md) | [H8 多段推論監査](semantics-multihop-h8.ja.md) | [基礎理論（柱 1〜4）](../foundational-theory.ja.md)

本レポートは、H5〜H8 で残っていた **壁 1（人間の事前変数仮説・ラベルを一切与えない自動因果変数発見）** に対し、Read-Only の学習済み 2 モデル（`openai-community/gpt2`・`Qwen/Qwen2.5-0.5B`）上で **ラベルゼロ部位自動特定 → ラベルゼロ 2 軸因果分離 → 共通 IR 署名付き S2 契約の自動生成・検証** までを一貫実行した実測記録である。

- 実装・観測記録・テスト:
  - H9 実測スクリプト・観測記録: [`semantics_h9_blind_discovery.py`](../../experiments/model_semantic_ir/semantics_h9_blind_discovery.py) / [`observations_semantics_h9_blind_discovery.json`](../../experiments/model_semantic_ir/observations_semantics_h9_blind_discovery.json)
  - 単体テスト: [`test_semantics_h9_blind_discovery.py`](../../experiments/model_semantic_ir/test_semantics_h9_blind_discovery.py)
  - Lean 4 代数補題: [`FoundationalBounds.lean`](../../experiments/formal_verification/NeruneVerify/FoundationalBounds.lean)（`rayleigh_causal_vs_nuisance_cross_bound`、依存公理なし・`sorryAx` ゼロ）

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
- **明確に残る限界**: 未ラベル 24 文からのレイリー商推定では `Axis 0` に `26°〜34°`（$\cos^2 = 0.69〜0.80$）の有限サンプル傾きが生じるため、GPT-2 `(L6, S2)` では教師ありオラクル（`79.2%`）との間に `37.5%` のギャップが残った。また今回の Stage 1 は「同一テンプレート上の未ラベル集合」を前提としており、任意長の異種文が混在する一般コーパスでの位置対応づけは依然として未解決課題である。

---

## 3. 再現コマンド

```powershell
# H9 ブラインド自動発見実測（GPT-2 Small + Qwen2.5-0.5B、約 127 秒）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/semantics_h9_blind_discovery.py

# 単体テスト（H2〜H9 + 共通 IR 全 24 テスト）
experiments/model_semantic_ir/.venv/Scripts/python.exe -m unittest experiments/model_semantic_ir/test_semantics_h9_blind_discovery.py experiments/model_semantic_ir/test_common_semantic_ir.py experiments/model_semantic_ir/test_semantics_h2_to_h6.py experiments/model_semantic_ir/test_semantics_h7_compositionality.py experiments/model_semantic_ir/test_semantics_h8_multihop.py -v

# Lean 4 ビルド & 公理監査
lake --dir experiments/formal_verification build
lake --dir experiments/formal_verification env lean experiments/formal_verification/AuditAxioms.lean
```
