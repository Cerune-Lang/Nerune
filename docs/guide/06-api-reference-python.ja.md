# Python 実験 API リファレンス

[総合入口へ戻る](README.ja.md) | [Cerune / Quantelia API リファレンス](07-api-reference-cerune.ja.md) | [編集手法選択ガイド](08-method-selection-guide.ja.md)

本書は `experiments/model_semantic_ir/` に実装済みの Python 編集・抽出・検証 API の正確なリファレンスです。**すべての実装は研究実験用であり、公開ライブラリとして API 固定されたものはまだありません。** 各 API には以下の区分を明記しています。

- **`[再利用候補]`**：契約が整理済みで、Cerune / Nerune へ段階的に移植・再利用する候補。
- **`[実験内部]`**：特定フェーズの検証・対照実験向け（オラクル仕様 `NDEditSpec` に依存するもの等）。
- **`[将来公開予定]`**：設計要件は整理済みだが、現行 Python/Cerune の公開パッケージ API としては未整備。

---

## 1. IR 抽出 API

### 1.1 `extract_strict_nd_ir_v2` `[再利用候補]`
- **定義場所**：`phase4a_strict_ir.py`
- **シグネチャ**：`extract_strict_nd_ir_v2(model: NDReLUMLP, task_kind: str, domain_radius: float = 1.0, probe_samples: int = 4096, probe_seed: int = 2026401, contrib_tol: float = 1e-7) -> StrictNDSemanticIRv2`
- **数学的意味**：$D = [-R, R]^d$ 上で $\ell_1$ 超立方体境界とモンテカルロプローブにより 7 状態分類を行い、$S_H \times \mathbb{R}_+^*$ 対称性を正規化して平面・束・領域表・5 メタデータを構築する。
- **適用モデル**：1 隠れ層 `NDReLUMLP`（任意次元 $d$、任意出力次元）。
- **保証範囲**：`mathematically_dead` / `always_on` / `constant_active` は $D$ 上で実数解析的に健全（`f64` 実装）。領域テーブル網羅率は有限プローブ依存（`empirical_probe`）。$D$ 外は `unknown`。

### 1.2 `extract_smooth_semantic_ir` `[再利用候補]`
- **定義場所**：`phase5b_smooth_activations.py`
- **シグネチャ**：`extract_smooth_semantic_ir(model: SmoothMLP, domain_radius: float = 1.0, eps_dead: float = 1e-3, bundle_cos_tol: float = 0.98, bundle_off_tol: float = 0.12) -> SmoothSemanticIR`
- **数学的意味**：置換 $S_H$ のみ正規化し、鋭さ $\gamma_i = \|w_{1,i}\|_2$ を保持。負側・正側の非単調極値 $z^*$ を含む解析的 $\ell_1$ 区間上界で `epsilon_quasi_dead` / `quasi_always_on` を認証する（監査修正済み）。

### 1.3 `compute_ibp_bounds` / `canonicalize_deep_mlp` `[再利用候補]`
- **定義場所**：`phase5c_deep_layers.py`
- **シグネチャ**：
  - `compute_ibp_bounds(model: DeepReLUMLP, domain_radius: float = 1.0) -> dict[str, Any]`
  - `canonicalize_deep_mlp(model: DeepReLUMLP, norm_tol: float = 1e-12) -> DeepReLUMLP`
- **数学的意味**：任意 $L$ 隠れ層 ReLU MLP に対し、層別 IBP（$W_\ell^+, W_\ell^-$ 分割）による健全な Dead 認証および全層対称性正規化を行う。

---

## 2. 編集操作 API 一覧

### 2.1 Bundle の移動・出力寄与変更（オラクル非依存・汎用 DSL）`[再利用候補]`
- **定義場所**：`phase4b_generic_blind.py`
- **シグネチャ**：
  - `GenericIREditOp(op_type: str, bundle_id: str, delta_offset: float = 0.0, delta_output_vec: np.ndarray | None = None)`
  - `apply_generic_bundle_patch(model: NDReLUMLP, ir: StrictNDSemanticIRv2, op: GenericIREditOp) -> NDReLUMLP`
- **数学的意味と変更重み**：
  - `op_type="shift_bundle"`：束 $B$ の各メンバー $m$ について `b1[m.raw_unit_index] += m.raw_weight_norm * delta_offset`（境界 $n_m \cdot x + c_m = 0$ を $-\Delta c$ 平行移動）。
  - `op_type="scale_bundle_output"`：束 $B$ の寄与比 $s_m = \|v_m\| / \sum \|v_k\|$ に応じ `W2[:, m.raw_unit_index] += (delta_output_vec * s_m) / m.raw_weight_norm`。
- **前後 IR**：対象束の `offset` または `total_output_vector` のみが変化。他束は不変。
- **前提・保証**：1 隠れ層 `NDReLUMLP`。**モデル自身の IR に対する代数的自己整合性**は $I$ 漏洩厳密 `0.0`（ID/OOD とも）。計算コスト $O(|B|)$・勾配 0 回・追加パラメータ 0。
- **副作用・失敗挙動**：存在しない `bundle_id` は `KeyError`。束が人間の意図する規則とズレている場合（Bundle Shattering や斜め基底）、モデル IR とは整合しても人間の期待とは乖離する。

### 2.2 オラクル照合付き直接束パッチ（事前競合警告付き）`[実験内部]`
- **定義場所**：`phase5a_noisy_curved.py`（IR v2 版） / `phase3_highdim.py`（IR v1 版）
- **シグネチャ**：`apply_strict_bundle_stage1(model: NDReLUMLP, ir: StrictNDSemanticIRv2, edit: NDEditSpec) -> tuple[NDReLUMLP, dict[str, Any]]`
- **変更重み**：照合した束メンバーの `W2`（`scale_slope`）または `b1`（`shift_boundary`）。照合 0 件時は無変更コピーを返す。
- **失敗検出**：`meta["conflict_predicted"]` が `no_aligned_bundle` / `multiple_bundles` / `normal_tilt` / `offset_drift` を編集前に報告。Phase 1〜5a の全直接編集評価で未警告失敗 `FN = 0`（`[2: 指定条件下での実測結果]`）。

### 2.3 Dead Unit への計算規則割当て `[再利用候補]`
- **定義場所**：`phase4b_generic_blind.py`（汎用 DSL 版） / `phase5a_noisy_curved.py`（`NDEditSpec` 版）
- **シグネチャ**：
  - `apply_generic_math_dead_alloc(model: NDReLUMLP, ir: StrictNDSemanticIRv2, op: GenericIREditOp) -> tuple[NDReLUMLP | None, dict[str, Any]]`
  - `apply_strict_math_dead_alloc(model: NDReLUMLP, ir: StrictNDSemanticIRv2, edit: NDEditSpec) -> tuple[NDReLUMLP | None, dict[str, Any]]`
- **数学的意味と変更重み**：`mathematically_dead(D)` プールから `scale` は 1 個、`shift` は 2 個（$\operatorname{ReLU}(z + \Delta c) - \operatorname{ReLU}(z)$）を消費し、`W1[d] = n`, `b1[d] = c`, `W2[:, d] = delta_v` を直接書き込む。既存生存ユニットは一切変更しない。
- **前提・保証**：回帰タスクかつ必要個数の `mathematically_dead(D)` ユニットが存在すること。不足時は `(None, {"applicable": False, ...})` を返して安全に拒否。**保証定義域 $D$ 上で $I$ 漏洩厳密 `0.0`**、勾配 0 回、追加パラメータ 0。$D$ 外（OOD）では割当て前の元ユニットが OOD で目覚めていた場合、非ゼロ差が生じ得る。

### 2.4 滑らか活性化の準 Dead 割当て＆鋭さパラメータ制御 `[再利用候補]`
- **定義場所**：`phase5b_smooth_activations.py`
- **シグネチャ**：`apply_sharpness_controlled_quasi_dead_alloc(model: SmoothMLP, ir: SmoothSemanticIR, target_normal: ndarray, target_offset: float, delta_slope: float, gamma_alloc: float, margin_eps: float = 0.04) -> tuple[SmoothMLP | None, dict[str, Any]]`
- **変更重み**：`epsilon_quasi_dead` ユニット `d0` に対し `W1[d0] = gamma_alloc * n`, `b1[d0] = gamma_alloc * c`, `W2[0, d0] = delta_slope / gamma_alloc`。
- **保証とトレードオフ**：戻り値 `meta["analytic_total_I_bound"]` が $D_{\text{ID}}$ 上の $I$ 最大漏洩上界を与える（元ユニット残留寄与 `old_unit_sup_contrib` が下限床になる）。$\gamma_{\text{alloc}} > |z^*| / \epsilon$ で非単調負のくぼみを $I$ 外へ追い出せるが、重みノルム $\|w_1\|_2 = \gamma_{\text{alloc}}$ が増大する。準 Dead 不足時は `None` を返す。

### 2.5 深層 Dead チャンネル鎖の構築・予約 Dead チャンネル利用 `[再利用候補]`
- **定義場所**：`phase5c_deep_layers.py`
- **シグネチャ**：`apply_deep_dead_channel_chain(model: DeepReLUMLP, ibp_dead_per_layer: list[list[int]], target_normal: ndarray, target_offset: float, delta_slope: float) -> tuple[DeepReLUMLP | None, dict[str, Any]]`
- **変更重み**：各層 $\ell = 1 \dots L$ の Dead ユニット `d_l = ibp_dead_per_layer[l][0]` について、既存下流列 `weights[l+1][:, d_l]` を 0 にクリアしたうえで、Layer 1 に $(n, c)$、Layer $2 \dots L$ に単位リレー $W_\ell[d_\ell, d_{\ell-1}] = 1, b_\ell[d_\ell] = 0$、出力層に $\Delta s$ を配線。
- **前提・保証**：全層に 1 個以上の IBP 認証済み Dead ユニットが必要（不足時は `None`）。IBP 認証した定義域 $D$ 上で $I$ 漏洩厳密 `0.0`（OOD 保証が必要な場合は `compute_ibp_bounds(model, domain_radius=2.0)` の Dead リストを渡す）。予約 Dead レーンを使う場合は学習前設計として予約分のパラメータ容量（例：$L=4$, 幅 8→9 で `+58` パラメータ）を事前確保する。

### 2.6 出力層限定編集（Stage 1.5）`[再利用候補]`
- **定義場所**：`phase5a_noisy_curved.py`（回帰閉形式リッジ）, `phase5c_deep_layers.py`（深層最終層）, `phase2_ir_v1.py`（分類凸最適化）
- **シグネチャ**：
  - `apply_nd_stage1_5_readout_reg(model, ir, edit, n_anchors=3000, anchor_seed=666001, margin_eps=0.04, lam_reg=1e-4)`
  - `apply_deep_readout_only(model, target_normal, target_offset, delta_slope, ...)`
- **変更重み**：隠れ層を完全凍結し、最終層の `(W_last, b_last)` のみを独立アンカー格子上で閉形式リッジ回帰（回帰・勾配 0 回・約 2〜3 ms）または凸最適化（分類）で更新。
- **限界**：1 層分類や曲線 ID では強力だが、深層（$L \ge 3$）や曲線 OOD では外挿崩壊しやすい。

### 2.7 IR 制約付き全層最適化（Stage 2）`[実験内部]`
- **定義場所**：`phase4b_generic_blind.py`（`apply_generic_stage2_solver`） / `phase3_highdim.py`（`apply_nd_mc_solver`）
- **変更重み**：全パラメータ $\theta$ をアンカー上の $(E, I)$ 損失＋$\|\theta - \theta_0\|^2$ 正則化で Adam + L-BFGS-B 最適化（固定ホールドアウト $E, I, B$ は一切参照しない）。
- **限界**：実行時間が大きく（`867〜1647 ms`）、高次元・非整列分類では OOD 外挿劣化が大きく `FT_with_replay` に劣る場合がある（Phase 4c）。

### 2.8 事前固定 $(E, I, B)$ 構築・検証と連続編集 `[再利用候補]`
- **定義場所**：`phase4b_generic_blind.py`
- **シグネチャ**：
  - `freeze_generic_eib(ir, op, X_heldout, margin_eps=0.04, reg_effect_tol=1e-3) -> dict[str, Any]`
  - `evaluate_generic_writeback(orig_model, edited_model, frozen, task_kind) -> dict[str, Any]`（監査修正済み：`n_E > 0 and n_I > 0` 必須、`n_E/n_I/n_B` を返却）
- **連続した複数の編集**：各編集ステップごとに `extract_strict_nd_ir_v2(m_k)` を再抽出し、前ステップのモデル $M_k$ に対して次の編集を適用する（実装例：`run_phase2.py` H4a、`run_phase4c.py` 連続 3 編集ストレス試験）。

---

## 3. 実行可能な最小使用例

[tutorial_walkthrough.py](../../experiments/model_semantic_ir/tutorial_walkthrough.py) に、抽出・束パッチ・Dead 割当て・$(E, I, B)$ 検証・失敗時の拒否までをすべて繋いだ実行可能な完全例を収録しています。
