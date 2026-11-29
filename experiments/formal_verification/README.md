# Nerune 形式検証実験パッケージ（`experiments/formal_verification`）

Nerune の双方向コンパイラ・編集契約・IBP・滑らか活性化境界を対象とした、**最小限の独立した Lean 4 (`v4.36.0`) 形式検証実験**です。

- **ゼロ外部依存・ゼロ `sorry`・ゼロ独自公理**: `mathlib4` や LibTorch を持ち込まず、Lean 4 カーネルのみで 18 定理・3 反例を数秒で機械検証します。
- **Cerune / Quantelia との責務分離**: Cerune 本体の Lean 検証基盤（`Cerune/experiments/lean/`, Lean `v4.34.1`）や Quantelia には手を入れず、Nerune の検証層として独立しています。
- **TorchLean とのツールチェーン整合**: [TorchLean](https://github.com/lean-dojo/TorchLean) と同一の `leanprover/lean4:v4.36.0` を採用しています。TorchLean / FloatLib の詳細調査および変換境界分析は [TorchLean 連携・形式検証設計メモ](../../docs/torchlean-formal-verification.ja.md) を参照してください。

---

## 1. 有限評価点テストと全称数学的証明の厳密な区別

| 検証区分 | 実行系 | 保証範囲 | 本リポジトリでの実体 |
| --- | --- | --- | --- |
| **全称数学的証明** (`universal_mathematical_proof`) | Lean 4.36.0 カーネル | 連続空間 $\forall x \in F^d$ または $\forall x \in [-R, R]^d$（非可算無限点）に対する構造的・代数的健全性 | 本パッケージ `NeruneVerify`（**18 定理 + 3 反例**、`sorryAx` / 独自公理ゼロ） |
| **有限評価点差分テスト** (`finite_grid_differential_testing`) | Rust `cargo test` + Cerune 4 経路 | 具体的な学習済み・コンパイル済み重みに対する有限格子点（例: 1681 点・441 点）での実装回帰検査（定義域全体の証明ではない） | `experiments/bidirectional_compiler/tests/bidirectional_tests.rs`（8 統合テスト） |
| **未解決の証明義務** (`unproven_open_obligation`) | 未証明 | まだ機械証明されていない境界・超越関数・浮動小数点丸め誤差・4 経路等価性（**証明済みとして扱わない**） | `observations_formal_v0.json` の `open_proof_obligations`（5 項目） |

---

## 2. 構成ファイルと証明済み定理一覧（18 定理 + 3 反例）

### モジュール構成

- [lean-toolchain](lean-toolchain): `leanprover/lean4:v4.36.0`
- [lakefile.toml](lakefile.toml): 独立パッケージ `nerune_formal`（ライブラリ `NeruneVerify`）
- [NeruneVerify/OrderedField.lean](NeruneVerify/OrderedField.lean): 順序体 `LinearOrderedField`、絶対値、`ReLU`、IBP 積区間補助定理
- [NeruneVerify/Vectors.lean](NeruneVerify/Vectors.lean): 有限次元内積 `dot`、$L_1$ ノルム、`inBox` / `inIntervalBox`、Holder 不等式・IBP 内積健全性
- [NeruneVerify/SemanticPreservation.lean](NeruneVerify/SemanticPreservation.lean): 優先課題 #1・#2（HIR/IR → NN、NN → IR）
- [NeruneVerify/DeadAndIBP.lean](NeruneVerify/DeadAndIBP.lean): 優先課題 #3・#5（単層・多層 Dead チェーン、IBP、丸め安全余裕 $\delta$）
- [NeruneVerify/EditContract.lean](NeruneVerify/EditContract.lean): 優先課題 #4（部分コンパイル編集契約 $E / I / B$・削除ヒンジ打消し）
- [NeruneVerify/SmoothBounds.lean](NeruneVerify/SmoothBounds.lean): 優先課題 #6（SiLU / tanh-GELU ゲート反射対称性、準 Dead パッチ $I_\varepsilon / E_\varepsilon$ 誤差上界）
- [NeruneVerify/Counterexamples.lean](NeruneVerify/Counterexamples.lean): 失敗条件の機械検証済み反例 3 件
- [AuditAxioms.lean](AuditAxioms.lean): 全 21 宣言の `#print axioms` 監査スクリプト
- [run_audit.py](run_audit.py): Lean ビルド・公理監査・IEEE-754 `f64` 数値反例実行・観測バンドル生成スクリプト
- [observations_formal_v0.json](observations_formal_v0.json): 最新の形式検証観測バンドル（定理・反例・既存コード監査・TorchLean 互換表・未解決証明義務）

### 証明済み定理（全件 `#print axioms` で標準公理のみ確認済み）

| ID | 優先領域 | 定理名 | 保証ドメイン | 対応する Nerune 実装 |
| --- | --- | --- | --- | --- |
| T1 | #1 HIR/IR→NN | `lower_ir_to_mlp_exact` | $\forall x \in F^d$ | `ir_to_nn.rs::compile_ir_to_mlp` |
| T2 | #2 NN→IR | `unit_positive_scale_invariant` | $\forall x \in F^d, s > 0$ | `nn_to_ir.rs::extract_semantic_ir`（$\mathbb{R}_+^*$ 正規化） |
| T3a | #2 NN→IR | `dead_unit_eval_zero` | $\forall x \in [-R, R]^d$ | `nn_to_ir.rs`（`MathematicallyDead`） |
| T3b | #2 NN→IR | `constant_active_unit_eval` | $\forall x \in F^d$ | `nn_to_ir.rs`（`ConstantActive`） |
| T3c | #2 NN→IR | `always_on_unit_eval` | $\forall x \in [-R, R]^d$ | `nn_to_ir.rs`（`MathematicallyAlwaysOn`） |
| T3d | #2 NN→IR | `zero_output_unit_eval` | $\forall x \in F^d$ | `nn_to_ir.rs`（`ExactZeroOutput`） |
| T4 | #1 2 層 HIR→NN | `nested_2layer_skip_exact` | $\forall a, x \in F^d, z \in F$ | `deep_model.rs::compile_nested_2layer_hir_to_deep_mlp` |
| T5 | #5 IBP | `ibp_dense_relu_sound` | $\forall x \in [\mathrm{lo}, \mathrm{hi}]$ | `deep_model.rs::ibp_forward_bounds` |
| T6 | #3 多層 Dead | `ibp_dead_unit_sound` | $\forall x \in [\mathrm{lo}, \mathrm{hi}]$ | `deep_model.rs::certify_deep_reserved_chains` |
| T7a | #3 深層チェーン | `deep_chain_step_sound` | $\forall x, x' \in F^{\mathrm{inD}}$（任意深さ $L$ 帰納段） | `deep_model.rs::patch_deep_mlp_via_reserved_chain` |
| T7b | #3 深層チェーン | `deep_chain_readout_exact` | $\forall a, a' \in F^h$ | `deep_model.rs::patch_deep_mlp_via_reserved_chain` |
| T8 | #5 丸め誤差 | `rounded_dead_cert_margin_sound` | $\forall x \in [-R, R]^d, |\widehat{\mathrm{pre}} - \mathrm{pre}| \le \delta$ | 監査発見 #1（`f64` 安全余裕 $\delta$ 契約） |
| T9 | #4 編集契約 | `direct_bundle_patch_eib_exact` | $\forall x \in F^d$（$E$ 厳密・$I$ 漏洩ゼロ） | `partial_patch.rs`（`DirectBundlePatch`） |
| T10 | #4 編集契約 | `certified_dead_alloc_eib_exact` | $\forall x \in [-R, R]^d$（$D \cap E$ 厳密・$D \cap I$ ゼロ） | `partial_patch.rs`（`CertifiedDeadAlloc`） |
| T11 | #4 編集契約 | `deleted_hinge_cancel_exact` | $\forall x \in F^d$ | 監査修正 #3（`diff_semantic_ir` 削除ヒンジ打消し） |
| T12 | #6 滑らか活性化 | `odd_gate_linear_gap_symmetry` | $\forall z \in F$（$g(z)+g(-z)=1$） | `smooth_model.rs::max_linear_gap_on_pos_interval`（SiLU・tanh-GELU） |
| T13 | #6 滑らか活性化 | `smooth_quasi_dead_patch_i_bound_sound` | $\forall x \in [-R, R]^d \cap I_\varepsilon$（`SmoothActCert` 条件付き） | `smooth_model.rs::patch_smooth_mlp_quasi_dead_with_bound` |
| T14 | #6 滑らか活性化 | `smooth_quasi_dead_patch_e_bound_sound` | $\forall x \in [-R, R]^d \cap E_\varepsilon$（`SmoothActCert` 条件付き） | `smooth_model.rs::patch_smooth_mlp_quasi_dead_with_bound` |

### 機械検証済み反例（`NeruneVerify.Counterexamples`）と実行可能数値反例

- **CE1 (`ood_dead_wakeup_counterexample`)**: ID 領域 $[-1, 1]^2$ で `MathematicallyDead` と認証されたユニットが OOD 領域 $[-2, 2]^2$ で再発火する反例。
- **CE2 (`non_isolated_chain_leakage_counterexample`)**: 列隔離（`W[r, dPrev] = 0`）を満たさない予約チャネルにパッチを当てると、下流活性ニューロンへ漏洩が発生する反例。
- **CE3 (`naive_zero_margin_roundoff_counterexample`) + IEEE-754 `f64` 数値反例**: `w = [1.0, 1e-16, 1e-16], b = -1.0, R = 1.0` で最近接丸めの `R * l1 + b == 0.0 <= 0.0` は偽の Dead 認証を出すが、Quantelia 型の bias-first 順伝播は `x = [1, 1, 1]` で `+2.0e-16 > 0.0` を出力する反例。

---

## 3. 再現手順

```sh
# 1. Lean 4.36.0 パッケージのビルド（数秒）
lake --dir experiments/formal_verification build

# 2. 全 21 宣言の公理監査（sorryAx / 独自公理ゼロを確認）
lake --dir experiments/formal_verification env lean experiments/formal_verification/AuditAxioms.lean

# 3. ビルド・公理監査・IEEE-754 f64 数値反例・観測バンドル生成を一括実行
python experiments/formal_verification/run_audit.py
```

---

## 4. 未解決の証明義務（明示的に未証明）

以下の 5 項目は `observations_formal_v0.json` に `unproven_open_obligation` として記録しており、**証明済みとして扱いません**。

1. **OPEN-1**: Cerune 実構文・実 HIR 評価意味論（`cerune-lang` / `hir_bridge.rs`）と `SemanticIR` 間のエンドツーエンド健全性。
2. **OPEN-2**: Mathlib 実数解析（`Real.exp`, `Real.log`, `Real.tanh`, `HasDerivAt`）による `SmoothActCert ℝ` の具体的インスタンス化（Softplus の $\ln 2 / \beta$ 上界、SiLU / tanh-GELU の極値点 $z^*$ および導関数証明）。
3. **OPEN-3**: `FloatLib` の `ExecFloat.Binary 11 52`（IEEE-754 `binary64`）を用いた外向き丸め IBP・Quantelia bias-first 左畳み込み `matvec_affine_f64`・純 Cerune `exp_f64`/`ln_f64`/`tanh_f64` 多項式近似誤差の機械証明。
4. **OPEN-4**: Cerune 4 実行経路（IR / MIR / SSA / VM）の `f64` テンソルプログラムに対する普遍的等価性証明（Cerune 側 `experiments/lean/` の `u8` 検証からの拡張）。
5. **OPEN-5**: 多層（$L \ge 2$）NN → Semantic IR 逆抽出の一意性・識別可能性（Phase 4b で非一意性を実証済み）。
