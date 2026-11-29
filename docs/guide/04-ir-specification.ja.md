# Model Semantic IR 構造仕様

[総合入口へ戻る](README.ja.md) | [入門チュートリアル](05-editing-tutorial.ja.md) | [Python API リファレンス](06-api-reference-python.ja.md) | [Cerune API リファレンス](07-api-reference-cerune.ja.md)

本書では、Model Semantic IR の各データ型とフィールドについて、**数学的意味・実装上の型・元の重み $(W, b)$ との対応関係**を整理し、IR の各世代（v0 / v1 / v2 / Smooth / Deep）の互換性と、実際に抽出した IR を 1 項目ずつ読み解く具体例を示します。

---

## 1. IR コア構造の全体像（IR v2 基準）

```mermaid
flowchart TD
    M["元モデル ReLUMLP (W1, b1, W2, b2)"] --> Ext["extract_strict_nd_ir_v2(model, task_kind, domain_radius)"]
    Ext --> IR["StrictNDSemanticIRv2"]
    IR --> GA["大域アフィン成分: global_A, global_b (Always-On / ConstantActive 吸収)"]
    IR --> UR["全ユニット監査表: unit_records (7状態分類 + 誤差上界)"]
    IR --> BP["正規化境界平面: boundary_planes (n, c, v + raw_unit_index / raw_weight_norm)"]
    IR --> BD["意味束: bundles (B0, B1, ... 平行平面の集約)"]
    IR --> RT["プローブ領域テーブル: region_table (pattern -> A_r, b_r)"]
    IR --> META["5 メタデータ契約: domain / assumptions / guarantee_level / uncertainty / provenance"]
```

---

## 2. データ型・フィールド仕様一覧

### 2.1 モデル全体の表現

| 実装クラス / 型 | 場所 | フィールド | 数学的意味と対応 |
| --- | --- | --- | --- |
| `NDReLUMLP` | Python `phase3_highdim.py` | `W1 (H, d)`, `b1 (H,)`, `W2 (D_out, H)`, `b2 (D_out,)` | 1 隠れ層 ReLU MLP：$f(x) = W_2 \operatorname{ReLU}(W_1 x + b_1) + b_2$ |
| `SmoothMLP` | Python `phase5b_smooth_activations.py` | `W1`, `b1`, `W2`, `b2`, `activation: ActivationSpec` | 1 隠れ層滑らか活性化 MLP：$f(x) = W_2 \phi(W_1 x + b_1) + b_2$ |
| `DeepReLUMLP` | Python `phase5c_deep_layers.py` | `weights: list[ndarray]`, `biases: list[ndarray]` | $L$ 隠れ層 ReLU MLP（`len(weights) == L + 1`） |
| `ReLUMLP` | Cerune `src/semantic_ir.ceru` | `d_in: i64`, `h: i64`, `w1: [f64]`, `b1: [f64]`, `w2: [f64]`, `b2: f64` | スカラー出力 1 隠れ層 ReLU MLP（`w1` は行優先の長さ `h * d_in` 配列） |

### 2.2 ユニットの状態分類（7 状態・IR v2）

Python `StrictUnitRecord.state` および Cerune `UnitState` enum は、保証定義域 $D_R = [-R, R]^d$ 上で各生ユニット $i$ を以下の 7 状態へ排他的に分類します（$z_{\max} = R \|w_{1,i}\|_1 + b_{1,i},\; z_{\min} = -R \|w_{1,i}\|_1 + b_{1,i}$）。

| 状態名（Python / Cerune） | 判定条件 | IR への組み込み方 | 編集時の扱い |
| --- | --- | --- | --- |
| `mathematically_dead` / `MathematicallyDead` | $z_{\max} \le 0$（ReLU のみ） | 出力計算から除外、`math_dead` プールへ登録 | **$D_R$ 上で安全に新規則を割当て可能**（$D_R$ 外は保証外） |
| `constant_active` / `ConstantActive` | $\|w_{1,i}\|_2 = 0,\; b_{1,i} > 0,\; \|w_{2,i}\| > 0$ | $w_{2,i} b_{1,i}$ を `global_b` へ厳密吸収 | 定数バイアス寄与であり Dead ではない |
| `mathematically_always_on` / `MathematicallyAlwaysOn` | $z_{\min} \ge 0,\; \|w_{1,i}\|_2 > 0,\; \|w_{2,i}\| > 0$ | $w_{2,i} w_{1,i}^\top$ を `global_A`、$w_{2,i} b_{1,i}$ を `global_b` へ吸収 | 境界を持たない大域線形成分 |
| `exact_zero_output` / `ExactZeroOutput` | $\|w_{2,i}\| = 0$（出力重み厳密 0） | 出力計算から除外 | 厳密ゼロ出力（Dead とは区別） |
| `negligible_contrib` / `NegligibleContrib` | $\|w_{2,i}\| \cdot z_{\max} < \text{tol}$ | 省略し、上界を `negligible_upper_bound` へ加算 | 数値近似による省略（誤差上界を明示） |
| `empirically_unobserved_rare_corner` / `RareCornerUnobserved` | $z_{\max} > 0, z_{\min} < 0$ だがプローブ全点で $z \le 0$ | **境界平面へ保持**（Dead には入れない！） | 希隅で発火し得るため破壊禁止 |
| `observed_boundary` / `ObservedBoundary` | プローブ上でオン・オフ両方を観測 | **境界平面・束の主対象** | 正規化束の抽出・直接編集対象 |

滑らかな活性化関数（`SmoothSemanticIR`）では、厳密な `mathematically_dead` が存在しないため、代わりに $z_{\max} \le 0$ かつ $|w_{2,i}| \sup_{z \in [z_{\min}, z_{\max}]} |\phi(z)| \le \varepsilon_{\text{dead}}$ を満たす **`epsilon_quasi_dead`** と、正側線形差が $\varepsilon_{\text{dead}}$ 以下の **`quasi_always_on`** を用います。

### 2.3 正規化ユニット（`StrictNDBoundaryPlane` / `SmoothUnitRecord`）と重み出自

| フィールド | 数学的意味 | 生重みとの対応関係 |
| --- | --- | --- |
| `plane_id` | 正規化ソート後の識別子（`P0, P1, ...`） | $S_H$ 置換に不変 |
| `normal` ($n_i$) | 単位法線ベクトル（$\|n_i\|_2 = 1$） | $w_{1,i} / \|w_{1,i}\|_2$ |
| `offset` ($c_i$) | 原点からの符号付き境界オフセット | $b_{1,i} / \|w_{1,i}\|_2$（境界は $n_i \cdot x + c_i = 0$） |
| `output_vector` ($v_i$) | 正規化出力寄与（傾き増分ベクトル） | $w_{2,i} \cdot \|w_{1,i}\|_2$（ReLU の正スケーリング不変量） |
| `sharpness_gamma` ($\gamma_i$) | 物理的鋭さ（Smooth IR のみ） | $\|w_{1,i}\|_2$（滑らか活性化では不変量ではなく遷移幅を支配） |
| `raw_unit_index` | 元の隠れ層インデックス（出自） | `W1[raw_unit_index]`, `b1[raw_unit_index]`, `W2[:, raw_unit_index]` |
| `raw_weight_norm` | 正規化前の元ノルム（出自） | $\|w_{1, \text{raw}}\|_2$（書き戻し時の逆変換係数：$\Delta b_1 = \text{norm} \cdot \Delta c,\; \Delta w_2 = \Delta v / \text{norm}$） |

### 2.4 意味束（`StrictNDPlaneBundle` / `SmoothBundle`）

| フィールド | 意味 |
| --- | --- |
| `bundle_id` | 正規化順の束識別子（`B0, B1, ...` / Smooth は `SB0, SB1, ...`）。汎用 IR 編集 DSL の指定対象。 |
| `normal` ($n_B$), `offset` ($c_B$) | 束内メンバーの出力ノルム加重平均法線・オフセット。 |
| `total_output_vector` ($v_B$) | 束内メンバーの合計出力寄与 $\sum_{m \in B} v_m$。 |
| `members` | 構成メンバー（`StrictNDBoundaryPlane` リスト）。各メンバーが元の重み出自を保持。 |
| `max_cos_spread`, `max_offset_spread` | 束内部の角度・位置のばらつき指標（大きいほど束の純度が低い）。 |

### 2.5 領域テーブル・5 メタデータ契約・編集操作

- **`region_table`**：活性化パターン $\sigma \mapsto (A_r, b_r)$ の辞書。
  - 1 隠れ層（`StrictNDSemanticIRv2`）では、IR 自身が持つ `boundary_planes` のみからパターン $(n_k \cdot x + c_k) > 0$ を計算して引くため、元モデルを呼ばずに独立評価できます。
  - 2 層以上（`StrictTwoLayerSemanticIRv2` / Phase 5c）では、出力計算 $(A_r x + b_r)$ は格納済みテーブルのみで行い未観測領域率を正確に計上しますが、**領域キー $(\sigma_1, \dots, \sigma_L)$ の生成には（正規化）モデルの順伝播事前活性化を利用している**点に注意してください。
- **5 メタデータ契約（IR v2）**：`domain`（定義域と外側 `unknown`）、`assumptions`（構造・活性化・型・プローブ数）、`guarantee_level`（`analytic_exact` / `machine_precision` / `empirical_probe`）、`uncertainty`（状態件数・希隅数・誤差上界・観測領域数）、`provenance`（束・平面から生ユニット番号への写像）。
- **汎用編集操作（`GenericIREditOp` / Cerune `GenericEditOp`）**：
  - `shift_bundle(bundle_id, delta_offset)`：束 `bundle_id` の境界オフセットを $\Delta c$ だけ平行移動。
  - `scale_bundle_output(bundle_id, delta_output_vec)`：束 `bundle_id` の出力傾き寄与を $\Delta v$ だけ加減。

---

## 3. IR 世代間の比較・互換性・実装状況

| 表現 | 対象モデル | 除去する対称性 | ユニット状態 | 実装（Python / Cerune） | 互換性・位置づけ |
| --- | --- | --- | --- | --- | --- |
| **IR v0** (`ir_core.py`) | 2D 1 隠れ層 ReLU | $S_H \times \mathbb{R}_+^*$ | 簡易 3 区分 | Python のみ | Phase 1 凍結版（格子探索依存） |
| **IR v1** (`phase2_ir_v1.py`, `phase3_highdim.py`) | 2D / $d$ 次元 1–2 層 ReLU | $S_H \times \mathbb{R}_+^*$ | 束導入、Dead 混在あり | Python のみ | Phase 2–3 凍結版（潜在定数活性バグあり） |
| **IR v2** (`phase4a_strict_ir.py`, `src/semantic_ir.ceru`) | 一般 $d$ 次元 1–2 層 ReLU | $S_H \times \mathbb{R}_+^*$ | **厳密 7 状態＋5 メタデータ** | **Python ＆ Cerune** | **現行標準契約**（Cerune は 1 隠れ層スカラー出力・平面単位実装） |
| **Smooth IR** (`phase5b_smooth_activations.py`) | 1 隠れ層 Softplus / GELU / SiLU | $S_H$ のみ（$\gamma$ 保持） | 6 状態（$\varepsilon$-準 Dead＋解析上界） | Python のみ | 非 ReLU 向け拡張 |
| **Deep IBP / Region** (`phase5c_deep_layers.py`) | 任意 $L$ 隠れ層 ReLU | $\prod_{\ell=1}^L (S_{h_\ell} \times \mathbb{R}_+^*)$ | 層別 IBP Dead vs 経験未発火 | Python のみ（IBP 部品は Quantelia `interval.ceru`） | 多層向け拡張 |

---

## 4. 実測抽出 IR を 1 項目ずつ読む具体例

[tutorial_walkthrough.py](../../experiments/model_semantic_ir/tutorial_walkthrough.py) を実際に実行した出力から、5 ユニット構成の 2D ReLU MLP（`u0` と `u3` が異なるスケールで同じ境界 $x_1 = 0.2$ を分担し、`u4` が Dead）の抽出結果を一項目ずつ読み解きます。

```text
Domain: hypercube [-1.0, 1.0]^2 (outside=unknown)
Guarantee levels: {'unit_dead_and_always_on': 'analytic_exact', 'canonical_plane_evaluation': 'machine_precision', 'region_table_coverage': 'empirical_probe'}
Unit state counts: {'mathematically_dead': 1, 'constant_active': 0, 'mathematically_always_on': 0, 'exact_zero_output': 0, 'negligible_contrib': 0, 'empirically_unobserved_rare_corner': 0, 'observed_boundary': 4}
Global affine: A=[[0.0, 0.0]], b=[0.25]
Extracted Bundles:
  B0: normal=[-1.0, 0.0], offset=-0.30000, total_v=[-1.2], members(raw_units)=[1]
  B1: normal=[0.0, 1.0], offset=-0.15000, total_v=[1.0], members(raw_units)=[2]
  B2: normal=[1.0, 0.0], offset=-0.20000, total_v=[1.5], members(raw_units)=[3, 0]
```

### 1 項目ずつの読み方

1. **`Domain: hypercube [-1.0, 1.0]^2 (outside=unknown)`**：この IR の Dead 認証やプローブ観測は $[-1, 1]^2$ 内部に対する主張であり、外側は保証対象外（`unknown`）。
2. **`Unit state counts`**：全 5 ユニットのうち、`mathematically_dead` が 1 個（生ユニット `u4`: $1.0 - 5.0 = -4.0 \le 0$）、`observed_boundary` が 4 個（`u0, u1, u2, u3`）。希隅ユニットや定数活性は 0 個。
3. **`Global affine: A=[[0, 0]], b=[0.25]`**：どの境界もオンになっていない領域（例：$x = (0, 0)$）での出力は定数 $0.25$。
4. **`B0: normal=[-1, 0], offset=-0.30, total_v=[-1.2], members=[1]`**：$-x_1 - 0.30 > 0$（つまり $x_1 < -0.30$）のとき $-1.2 \cdot (-x_1 - 0.30)$ を足す規則。元のユニット 1 のみで構成。
5. **`B1: normal=[0, 1], offset=-0.15, total_v=[1.0], members=[2]`**：$x_2 > 0.15$ のとき $+1.0 \cdot (x_2 - 0.15)$ を足す規則。
6. **`B2: normal=[1, 0], offset=-0.20, total_v=[1.5], members=[3, 0]`**：元のモデルでは `u0`（$w_1=[2,0], b_1=-0.4, w_2=0.45 \implies v=0.9$）と `u3`（$w_1=[0.5,0], b_1=-0.1, w_2=1.2 \implies v=0.6$）に分裂していた 2 ユニットが、正規化によって同じ境界 $x_1 = 0.20$ の単一束 `B2`（合計傾き $0.9 + 0.6 = 1.5$）へ統合されていることが一目で読めます。
