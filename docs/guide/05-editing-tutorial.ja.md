# Model Semantic IR 編集入門チュートリアル

[総合入口へ戻る](README.ja.md) | [IR 構造仕様](04-ir-specification.ja.md) | [編集手法選択ガイド](08-method-selection-guide.ja.md)

このチュートリアルは、**読者自身が AI に頼らず自分の手で Model Semantic IR を抽出・読解・編集・検証・拒否できるようになること**を目的としています。

以下のコードと出力はすべて、実際に実行可能なスクリプト [tutorial_walkthrough.py](../../experiments/model_semantic_ir/tutorial_walkthrough.py) を手元で実行して確認した実出力です。先頭の `EDIT_DELTA_SLOPE` 等を書き換えて再実行すると、出力と重み差分の変化をその場で観察できます。

```powershell
# Python チュートリアルの実行
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/tutorial_walkthrough.py

# Cerune 再現版の実行（同じ考え方）
cerune run examples/model_semantic_ir_v2.ceru
```

---

## 第 1 部：手計算できる 2D モデルでの編集（手順 1〜12）

### 手順 1：モデルの構築

次の計算を行う 5 ユニットの 2D ReLU MLP を作ります。

$$y(x_1, x_2) = 0.25 + \underbrace{1.5 \operatorname{ReLU}(x_1 - 0.20)}_{\text{u0 (0.9) + u3 (0.6) に分割}} - 1.2 \operatorname{ReLU}(-x_1 - 0.30) + 1.0 \operatorname{ReLU}(x_2 - 0.15)$$

あえて `u0`（重みノルム `2.0`）と `u3`（重みノルム `0.5`）に分割してスケールも変え、`u4` を `[-1, 1]^2` 上で厳密 Dead（$x_1 - 5.0 \le -4.0 < 0$）にしています。

```python
W1 = np.array([
    [ 2.0, 0.0],  # u0: ||w||=2.0, c=-0.20, v = 0.45 * 2.0 = 0.9
    [-1.0, 0.0],  # u1: ||w||=1.0, c=-0.30, v = -1.2
    [ 0.0, 1.0],  # u2: ||w||=1.0, c=-0.15, v = +1.0
    [ 0.5, 0.0],  # u3: ||w||=0.5, c=-0.20, v = 1.20 * 0.5 = 0.6
    [ 1.0, 0.0],  # u4: max on [-1,1]^2 is -4.0 <= 0 -> mathematically_dead
])
b1 = np.array([-0.40, -0.30, -0.15, -0.10, -5.0])
W2 = np.array([[0.45, -1.20, 1.00, 1.20, 3.00]])
b2 = np.array([0.25])
m0 = NDReLUMLP(W1, b1, W2, b2)
```

### 手順 2：編集前モデルの実行

3 つの確認点（$E$ の点 `[0.60, 0]`、$I$ の点 `[-0.50, 0]`、境界近傍 $B$ の点 `[0.21, 0]`）で出力を確認します。

- `[0.60, 0]`：$0.25 + 1.5 \times (0.60 - 0.20) = \mathbf{0.85}$
- `[-0.50, 0]`：$0.25 - 1.2 \times (0.50 - 0.30) = \mathbf{0.01}$
- `[0.21, 0]`：$0.25 + 1.5 \times 0.01 = \mathbf{0.265}$

```text
Step 2 - Pre-edit outputs on [E_pt, I_pt, B_pt]: [0.85, 0.01, 0.265]
```

### 手順 3・4：Model Semantic IR の抽出と読み方

```python
ir0 = extract_strict_nd_ir_v2(m0, task_kind="regression", domain_radius=1.0)
```

実出力：

```text
Domain: hypercube [-1.0, 1.0]^2 (outside=unknown)
Unit state counts: {'mathematically_dead': 1, ..., 'observed_boundary': 4}
Global affine: A=[[0.0, 0.0]], b=[0.25]
Extracted Bundles:
  B0: normal=[-1.0, 0.0], offset=-0.30000, total_v=[-1.2], members(raw_units)=[1]
  B1: normal=[0.0, 1.0], offset=-0.15000, total_v=[1.0], members(raw_units)=[2]
  B2: normal=[1.0, 0.0], offset=-0.20000, total_v=[1.5], members(raw_units)=[3, 0]
```

ここで、**どの値を操作すると何が変わるか**がそのまま読めます。

- `B2.total_v` を `+1.5` 増やす $\implies$ **$x_1 > 0.20$ の領域だけ**で傾きが `1.5 -> 3.0` になり、$x_1 \le 0.20$ の出力は一切変わらない。
- `B2.offset` を `+0.25` 増やす $\implies$ 折れ曲がり位置が $x_1 = 0.20$ から $x_1 = -0.05$ へ平行移動する。

### 手順 5・6：編集対象束の特定と編集内容の指定

```python
target_bundle = [b for b in ir0.bundles if b.normal[0] > 0.99][0]  # B2
op = GenericIREditOp(
    op_type="scale_bundle_output",
    bundle_id=target_bundle.bundle_id,  # "B2"
    delta_output_vec=np.array([1.5]),
)
```

### 手順 7：編集後の計算結果の事前予測（重み変更前）

```python
y_pred_pts = evaluate_generic_edited_ir(ir0, op, pts)[:, 0]
```

実出力：

```text
Step 7 - IR pre-edit predicted outputs on [E_pt, I_pt, B_pt]: [1.45, 0.01, 0.28]
         Expected delta on E_pt (x1=0.60): 1.5 * (0.60 - 0.20) = +0.600000
```

手計算 `0.85 + 0.60 = 1.45`、不変点 `0.01 -> 0.01`（変化ゼロ）と完全一致します。

### 手順 8：$E / I / B$ 集合の構築と固定（重み変更前）

```python
frozen_id = freeze_generic_eib(ir0, op, X_id, margin_eps=0.04)
frozen_ood = freeze_generic_eib(ir0, op, X_ood, margin_eps=0.04)
```

実出力：`Step 8 - Frozen ID sizes: n_E=727, n_I=1193, n_B=80`。この時点で検証セットが凍結され、以下の書き戻し関数には一切渡されません。

### 手順 9：IR から重みへの書き戻し（2 方式を比較）

```python
m1_bundle = apply_generic_bundle_patch(m0, ir0, op)      # 既存束 B2 (u0, u3) を直接更新
m1_dead, dead_meta = apply_generic_math_dead_alloc(m0, ir0, op)  # Dead ユニット u4 へ割当て
```

### 手順 10・11：編集済みモデルの実行と、重み・IR 差分の確認

実出力：

```text
Step 10 - Post-edit outputs (Bundle Patch): [1.45, 0.01, 0.28]
Step 11 - Weight diff W2 (Bundle Patch - Orig): [0.45, 0.0, 0.0, 1.2, 0.0]
          Weight diff W2 (Dead Alloc   - Orig): [0.0, 0.0, 0.0, 0.0, -1.5]
          Bundle slope before -> after: 1.5000 -> 3.0000
```

**なぜ `W2` の差分が `u0: +0.45`, `u3: +1.20` になるのか（手計算で確認）**：

- `u0` の元の寄与比は $0.9 / 1.5 = 0.6$、元ノルム `2.0` $\implies \Delta w_{2,0} = (1.5 \times 0.6) / 2.0 = \mathbf{+0.45}$。
- `u3` の元の寄与比は $0.6 / 1.5 = 0.4$、元ノルム `0.5` $\implies \Delta w_{2,3} = (1.5 \times 0.4) / 0.5 = \mathbf{+1.20}$。
- 一方、Dead 割当て（`m1_dead`）では `u0`〜`u3` を一切触らず、`u4` だけを $w_{1,4} = [1, 0],\; b_{1,4} = -0.20,\; w_{2,4} = +1.5$（元は `3.0` なので差分 `-1.5`）へ書き換えています。

### 手順 12：事前固定 $(E, I, B)$ での検証

実出力：

```text
Step 12 - Bundle Patch ID : passed=True, mae_E=8.392e-17 (machine_precision), mae_I=0.000e+00 (exact_zero)
          Bundle Patch OOD: passed=True, mae_E=2.474e-16, mae_I=0.000e+00
          Dead Alloc   ID : passed=True (meta={'applicable': True, 'allocated': 1}), mae_E=7.949e-17, mae_I=0.000e+00
          Dead Alloc   OOD: passed=True, mae_E=1.559e-16, mae_I=0.000e+00
```

---

## 第 2 部：学習済みモデルでの失敗原因調査と安全な拒否（手順 13〜14）

実際の学習済みモデル（特に滑らかな曲線関数を学習したモデル）では、直接編集が成立しないケースが普通に起きます。`tutorial_walkthrough.py` の Part 2 では、相関・ノイズ付き曲線モデル（`curved_risk_corr_d6`、16 ユニット）を学習して意図的に単一束編集を試みます。

実出力：

```text
Trained curved model: clean_val_mae=0.0256, observed_units=16, bundles=16, math_dead=0
Step 13 - Pre-edit conflict check: True reasons: ['normal_tilt', 'offset_drift']
          Candidate eval: passed=False, mae_E=0.1204 (exceeds_tolerance), mae_I=0.0002 (within_tolerance)
Step 14 - REJECTED candidate edit & kept original model untouched.
          Post-rollback output diff vs original: 0.0e+00
```

### 手順 13：失敗時の原因調査チェックリスト

1. **`observed_units == bundles`（16 == 16）**：束圧縮が起きていない（Bundle Shattering）。真の関数が滑らか曲線のため、1 個のヒンジが複数ユニットに分散している。
2. **`conflict_reasons: ['normal_tilt', 'offset_drift']`**：照合した束の法線が傾き、オフセットもずれているため、編集前に競合警告が発火した。
3. **`math_dead == 0`**：安全な Dead 割当ても使えない。
4. **判断**：直接編集は適用不能であり、もし編集を続けるなら `FT_with_replay` へ切り替えるか、編集自体を拒否する。

### 手順 14：編集の安全な拒否と取り消し（ロールバック）

Nerune / 実験コードのすべての書き戻し関数は**元モデル `m0` を破壊せず新しいコピーを返す**純粋な変換として設計されています。したがって、事前競合警告が出た時点、または固定 $(E, I, B)$ 評価が `passed=False` になった時点で**候補モデルを破棄して `m0` を維持するだけ**で、出力差 `0.0` で安全にロールバックできます。

---

## API 経由の編集 vs 生重み・IR 値の直接操作の違い

| 観点 | API 経由（`apply_generic_bundle_patch` 等） | 生重み `W1, b1, W2, b2` の直接手編集 | IR 構造体フィールドの直接書き換え |
| --- | --- | --- | --- |
| スケール逆変換（$\Delta b_1 = \|w_1\| \Delta c$ 等） | 出自 `raw_weight_norm` から自動計算 | 手動でノルム計算が必要（誤ると境界移動量がズレる） | IR 評価出力だけ変わり、**元モデルの重みには反映されない** |
| 分割された平行ユニット（例：`u0` + `u3`） | 束メンバー全員へ自動で比例分配 | 片方だけ変えてしまい不整合になりやすい | 同上（書き戻し工程が別途必要） |
| 事前競合検査・ロールバック | 警告＋非破壊コピー返却 | 自己責任 | 事前予測のシミュレーション用途としては有効 |

**推奨される使い方**：まず IR 構造体や `GenericIREditOp` 上で「どの束をどれだけ動かすとどう変わるか」を事前予測（手順 7）し、納得してから API 経由で書き戻し（手順 9）＋固定 $(E, I, B)$ で検証（手順 12）する流れが安全です。
