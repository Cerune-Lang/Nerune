# Cerune / Quantelia API リファレンス

[総合入口へ戻る](README.ja.md) | [Python API リファレンス](06-api-reference-python.ja.md) | [IR 構造仕様](04-ir-specification.ja.md)

本書は、Cerune 言語で実装・4 実行経路検証済みの **Nerune（Model Semantic IR v2）** と **Quantelia（汎用数値・区間演算・誤差階層）** の API リファレンスです。**Python 実験実装で利用できるが Cerune では未実装の機能も明確に区別**しています。

> **重要**：現時点の Cerune / Quantelia 実装はすべて試作・実験段階（`[再利用候補]`）であり、公開パッケージとして API 固定されたものではありません。

---

## 1. Nerune（Cerune 実装）：`src/semantic_ir.ceru`

検証例：[examples/model_semantic_ir_v2.ceru](../../examples/model_semantic_ir_v2.ceru)（`cerune check` / `run` / `run-mir` / `run-mir --ssa` / `run-vm` の全 4 経路でバイト完全一致確認済み）。

### 1.1 主要な型と Enum

| 型 / Enum | 定義 | 意味 |
| --- | --- | --- |
| `ReLUMLP` | `{ d_in: i64, h: i64, w1: [f64], b1: [f64], w2: [f64], b2: f64 }` | スカラー出力 1 隠れ層 ReLU MLP（`w1` は行優先 `h * d_in`） |
| `UnitState` | `MathematicallyDead` / `ConstantActive` / `MathematicallyAlwaysOn` / `ExactZeroOutput` / `NegligibleContrib` / `RareCornerUnobserved` / `ObservedBoundary` | 定義域 $[-R, R]^d$ 上の厳密 7 状態分類 |
| `ErrorTier` | `ExactZero` / `MachinePrecision` / `WithinTolerance` / `ExceedsTolerance` | IEEE 754 `f64` 誤差 4 階層 |
| `SemanticIRv2` | `{ d_in, domain_radius, global_a, global_b, num_planes, planes_n, planes_c, planes_v, plane_raw_idx, plane_raw_norm, num_math_dead, math_dead_indices, count_*, negligible_upper_bound }` | 正規化済み平面配列（出自・Dead プール・7 状態集計付き） |
| `GenericEditOp` | `ShiftPlane { plane_idx: i64, delta_offset: f64 }` / `ScalePlaneOutput { plane_idx: i64, delta_slope: f64 }` | タスク非依存の汎用 IR 編集操作 |
| `DeadAllocResult` | `Allocated { model: ReLUMLP, units_used: i64 }` / `InsufficientDead { available: i64, needed: i64 }` | Dead 割当ての回復可能な結果型 |
| `EIBReport` | `{ n_e, n_i, n_b, mae_e, max_e, mae_i, max_i, tier_e, tier_i, passed }` | 事前固定 $(E, I, B)$ 反証テスト結果（`n_e > 0 && n_i > 0` 必須） |

### 1.2 主要な公開関数

| 関数シグネチャ | 数学的意味・変更対象・保証 |
| --- | --- |
| `forward_one(m: ReLUMLP, x: [f64]) -> f64` | 単一サンプル $x \in \mathbb{R}^{d_{\text{in}}}$ に対する順伝播。配列値コピーを避けるため単一ベクトルを受ける。 |
| `apply_symmetry_transform(m: ReLUMLP, perm: [i64], scales: [f64]) -> ReLUMLP` | 厳密な $S_H \times \mathbb{R}_+^*$ 対称性変換を適用。 |
| `classify_unit_on_domain(m, unit_idx, domain_radius, probe_xs, n_probe, contrib_tol) -> UnitState` | $\ell_1$ 超立方体境界とプローブにより単一ユニットを 7 状態分類（$w=0, b>0$ の定数活性を正しく分離）。 |
| `extract_semantic_ir_v2(m, domain_radius, probe_xs, n_probe, contrib_tol) -> SemanticIRv2` | 7 状態分類＋選択ソートによる $S_H \times \mathbb{R}_+^*$ 正規化 IR を抽出。 |
| `evaluate_ir_one(ir: SemanticIRv2, x: [f64]) -> f64` | IR 単独評価（`negligible_upper_bound == 0` のとき元モデルと機械精度内一致）。 |
| `canonical_ir_max_diff(a: SemanticIRv2, b: SemanticIRv2) -> f64` | 2 つの正規化 IR のパラメータ最大差（対称性不変性検査用）。 |
| `evaluate_edited_ir_one(ir, op, x) -> f64` / `edit_boundary_distance(ir, op, x) -> f64` | 重み変更前の編集後出力予測と境界距離。 |
| `apply_direct_plane_patch(m, ir, op) -> ReLUMLP` | `ShiftPlane` は `b1[raw_i] += norm * delta_offset`、`ScalePlaneOutput` は `W2[raw_i] += delta_slope / norm`。元モデルは不変（コピー返却）。 |
| `apply_math_dead_alloc(m, ir, op) -> DeadAllocResult` | 認証済み `MathematicallyDead` ユニット（`Scale`: 1 個、`Shift`: 2 個）へ割当て。不足時は `InsufficientDead` を返す。 |
| `evaluate_frozen_eib(m0, m1, ir, op, xs, n_pts, margin_eps, pass_tol) -> EIBReport` | 固定点群上で $(E, I, B)$ 分割と誤差階層・合否判定を実行（`n_e == 0` や `n_i == 0` は自動不合格）。 |

---

## 2. Quantelia（汎用数値基盤・ML 非依存）

リポジトリ：[Cerune-Lang/Quantelia](https://github.com/Cerune-Lang/Quantelia)（Nerune やニューラルネットへの依存を一切持ちません）。

| モジュール | 公開型・関数 | 役割（4 実行経路でバイト一致検証済み） |
| --- | --- | --- |
| `src/shape.ceru` | `ShapeCheck` (`Valid` / `NegativeDimension` / `LengthMismatch`), `check_shape`, `is_valid_shape` | 負の次元・要素数不一致を回復可能な値として検証 |
| `src/tensor_f32.ceru` / `src/tensor_f64.ceru` | `TensorF32` / `TensorF64`, `from_data`, `rank`, `numel`, `validate` | 1 次元配列＋shape コンテナと入口検証 |
| `src/linalg.ceru` | `abs_f64`, `max_f64`, `min_f64`, `sqrt_f64`, `l1_norm_f64`, `l2_norm_f64`, `dot_f64`, `row_l1_norm_f64`, `row_l2_norm_f64`, `matvec_affine_f64` | 決定論的ループ順による `f64` 基礎線形代数 |
| `src/interval.ceru` | `IntervalF64`, `BoxF64`, `affine_row_bounds_symmetric`, `box_propagate_affine`, `box_clamp_lower`, `box_contains_vector` | 対称超立方体 $\ell_1$ 区間境界と $W^+, W^-$ 正負分割による多段ボックス区間伝播 |
| `src/error_tier.ceru` | `ErrorTier`, `classify_error_tier`, `is_exact_zero`, `is_machine_precision_or_better`, `max_abs_diff_f64` | IEEE 754 `f64` 誤差 4 階層分類 |

---

## 3. Python 実装と Cerune 実装の機能差分（未実装機能の明示）

Cerune で未実装の機能を「使える」と誤解しないよう、実装状況を厳密に対比します。

| 機能 | Python 実験実装 | Cerune 実装（Nerune / Quantelia） |
| --- | --- | --- |
| 1 隠れ層スカラー ReLU IR v2 抽出・7 状態分離・対称性正規化 | 実装済み | **実装済み**（`Nerune/src/semantic_ir.ceru`） |
| 直接平面パッチ・厳密 Dead 割当て・$(E, I, B)$ 反証テスト | 実装済み | **実装済み**（`Nerune/src/semantic_ir.ceru`） |
| 多段ボックス区間伝播（IBP 計算核） | 実装済み | **実装済み**（`Quantelia/src/interval.ceru`） |
| 平行ユニットの束統合（`PlaneBundle`） | 実装済み | **未実装**（現行 Cerune 版は単一平面単位） |
| 多出力分類モデル（`D_out > 1`・`argmax`） | 実装済み | **未実装** |
| 勾配降下学習ループ・Autograd・Stage 1.5・Stage 2・FT | 実装済み | **未実装**（解析的重みモデルのみ検証） |
| 滑らかな活性化関数（Softplus / GELU / SiLU）IR・鋭さダイヤル | 実装済み | **未実装** |
| 2〜4 隠れ層モデル本体・深層 Dead チャンネル鎖・領域テーブル | 実装済み | **未実装** |
| Nerune から Quantelia への直接 `import` 統合 | — | **未実装**（submodule 等での固定コミット参照は今後検討） |
