# Nerune 双方向コンパイラ・3 階層 IR・静的リンカ（`bidirectional_compiler`）

[ドキュメント案内](../../docs/README.md) | [中間表現仕様](../../docs/specs/neir-specification.ja.md) | [接続規約・スキル結合仕様](../../docs/specs/nabi-ani-specification.ja.md) | [技術ガイド](../../docs/guide/README.ja.md)

このクレート（`nerune-bidir-exp`、同梱 CLI `nerune-neir`）は、Cerune（セルーン）のコンパイラライブラリ `cerune-lang`（[v0.12.0](https://github.com/Cerune-Lang/Cerune/releases/tag/v0.12.0)、コミット `1cd4dd3a`）を直接リンクし、小規模な区分線形モデルに対する双方向変換・解析的静的リンク・89M バンドルの独立 SHA-256 監査を行う Rust 実装です。

```text
Cerune Source  ⇄  Cerune HIR  ⇄  3 階層テキスト IR（規則 / 回路 / 演算グラフ）・JSON IR  ⇄  MLP ＆ モデルバンドル
```

### 成立する範囲と明示的に拒否する範囲
- 成立する範囲: 純粋なアフィン結合＋`relu`（**単層・任意深さ $L \ge 1$ 入れ子・多出力 $m \ge 1$**）の Cerune 関数に対する HIR ⇄ IR ⇄ MLP ⇄ 再構築 Cerune Source の解析等価変換（差分 $\le 10^{-12}$）、連続領域差分翻訳検証（Naive IBP / Coupled Diff-IBP / **SISM 付き Differential Zonotope**＋BnB＋VeryDiff Margin Top-1）、Theorem T8 `f64` 安全マージン付き深層 Dead 鎖認証、One-Sided Jacobi SVD による深層 ReLU 局所識別可能性・隠れ対称性監査（`OPEN-5`）、未使用ユニット枠を用いた局所編集、$\ell_1$-Farkas / 球面 Cauchy-Schwarz 条件に基づく 2 モジュールの静的結合、89M バンドルの Pure Rust SHA-256 整合性監査（`src/nabi_bundle.rs`）、Common Semantic IR v0.2.0 S2 契約の独立検証（`src/common_semantic_ir.rs` / `nerune-neir verify-s2`）、および `nerune-circuit-overlay-v1` オーバーレイバンドル一式の Python ゼロ Pure Rust 監査（`src/overlay_bundle.rs` / `nerune-neir verify-overlay`）。
- 意図的に拒否する範囲: ループや I/O を含む一般プログラム、非区分線形な双線形積（`x0 * x1`）や不連続関数（階段関数）、隠れユニット容量超過、未整列ヒンジへの直接パッチ適用、評価領域が空になる編集仕様などは、暗黙近似せず 7 種の失敗分類（`src/diagnostics.rs`）で拒否します。
- 関連ツール: GUI 版の [`tools/nerune_studio/`](../../tools/nerune_studio/README.md) は本クレートをプロセス内リンクして利用しています。

> 注記: 以下 1〜4 節は本クレートの原型となった v0 ハーネス（`observations_v0/` の成功 3 ケース＋意図した失敗 7 ケース）の記録です。拡張された CLI・JSON 中間表現・3 階層テキスト IR の仕様は [中間表現仕様](../../docs/specs/neir-specification.ja.md) と [examples/ir/README.md](../../examples/ir/README.md) を参照してください。

> **重要（責務の区別）**:
> 本ハーネスは「Cerune 言語で書かれた解析スクリプトを Cerune 実行系で動かすこと（`examples/model_semantic_ir_v2.ceru`）」ではなく、**Cerune フロントエンドが生成した実 HIR（`cerune_lang::ir::Program`）を Model Semantic IR 経由でニューラルネットワーク重みへ解析的にコンパイルし、逆に学習済み NN 重みから人間可読な Cerune Source を復元して、編集差分を既存モデルへ部分コンパイルする双方向パイプライン**を検証します。

---

## 1. ディレクトリ構成

本ハーネスは、最小双方向パイプラインの各責務を明確に分離した以下のモジュール群で構成されています。

| パス | 役割 |
| --- | --- |
| `Cargo.toml` | `cerune-lang`（固定コミット）＋ `serde` / `serde_json` を参照する実験クレート定義 |
| `src/diagnostics.rs` | 7 種の `FailureCategory` と `CompilerDiagnostic`（`hir_node_id`, `SpanInfo` 付き） |
| `src/model.rs` | 1 隠れ層 `ReLUMLP` 推論、重み差分 `WeightDiffSummary`、Python 学習済みモデル読込 |
| `src/semantic_ir.rs` | `ModelSemanticIR`（v2）、正規化 `BoundaryPlane`、`PlaneBundle`、7 状態分類、独立 IR インタプリタ、`ErrorTier` |
| `src/hir_to_ir.rs` | 実 `cerune_lang::ir::Program` → `ModelSemanticIR` 変換（`.ceir` テキスト解析は一切行わない） |
| `src/ir_to_nn.rs` | `ModelSemanticIR` → 解析的 1 隠れ層 ReLU MLP 生成（最適化・暗黙フォールバックなし、容量上限検査付き） |
| `src/nn_to_ir.rs` | `ReLUMLP` → `ModelSemanticIR` 抽出（$\ell_1$ 厳密上下界、7 状態判定、正負アフィン対の復元、束化） |
| `src/ir_to_source.rs` | `ModelSemanticIR` → 人間可読 Cerune Source 復元（`ExactPlanes` / `Bundles` 粒度、定義域・保証・出自コメント付き、未検証ラベル捏造なし） |
| `src/partial_patch.rs` | IR 差分抽出（`diff_semantic_ir`）および既存モデルへの部分コンパイル（`DirectBundlePatch` / `CertifiedDeadAlloc`、無断フォールバック禁止） |
| `src/verify.rs` | 3 経路独立比較（実 `cerune_lang::ir_executor::run` vs 独立 IR インタプリタ vs NN forward）および事前固定 $(E, I, B)$ 評価（ID / OOD、空 $E$・空 $I$ 拒否） |
| `src/deep_model.rs` | 任意深さ・多出力 `DeepReLUMLP`（`output_dim`, `forward_vec`）、多層 IBP・Theorem T8 `f64` 安全マージン付き深層 Dead 鎖認証（`certify_deep_dead_chain_t8_margin`）、任意深さ $L \ge 1$・多出力 $m \ge 1$ Cerune HIR 解析 lowering（`compile_arbitrary_depth_hir_to_deep_mlp`, `compile_multi_output_hir_to_deep_mlp`）、および正スケーリング正規化＋T8 IBP 枝刈り付き Cerune Source 再構築（`reconstruct_deep_cerune_source`） |
| `src/diff_verify.rs` | 連続領域差分翻訳検証器（`NaiveIndependentIbp`・ReluDiff 型 `CoupledDiffIbp`・**半球不変 SISM（HI-SISM: `T88 + T104`）付き `DifferentialZonotope`**＋Branch-and-Bound＋反例探索＋VeryDiff Margin-Certified Top-1 等価性、全演算 T8 `f64` 外側丸め付き） |
| `src/identifiability.rs` | 深層 ReLU 局所識別可能性・隠れ対称性監査器（ReLU キンク測度零フィルタ、外部依存ゼロ One-Sided Jacobi SVD、Layer-0 置換・スケール同値判定、および $L=2$ 隠れ対称性証人ペア構築 `OPEN-5`） |
| `src/smooth_model.rs` | 滑らかな活性化（`Softplus` / `SiLU` / `GELU`）の厳密内部極値 $z^*$・変曲点 $\pm z_{\text{inf}}$・弦緩和・任意深さ多出力 `DeepSmoothMLP`・Read-Only `SwiGLU` 残差オーバーレイ構造、鋭さダイヤル $\gamma$ 部分コンパイル、および ID 解析誤差上界証明 |
| `src/smooth_diff_verify.rs` | 滑らか活性化（`Softplus` / `SiLU` / `tanh-GELU`）の MVT Coupled Smooth Diff-IBP・2 次タイトな Centered-Slope Smooth Diff-Zonotope＋BnB＋VeryDiff Top-1 認証、および Read-Only `SwiGLU` 残差オーバーレイ厳密相殺・3× BOS ノルムスパイク監査器 |
| `src/looped_transformer.rs` | Looped / Recurrent-Depth Transformer（Prelude→共有ブロック×$R$＋入力注入→Coda）、静的上限付き `while` ループ HIR 双方向変換（非有界ループは `F2` 拒否維持）、`unroll_relu_to_deep_mlp`（T86 スキップ対厳密展開）、$r$ ステップ Coupled Loop Diff-IBP＆Banach 縮小均一上界、動的 Exit Gate、DeepLoop 残差スケーリング監査、および CEGIS 型 Verified-iWSP 検証（`witness_bundle` 付き） |
| `src/ir_simplify.rs` | Semantic IR 二層厳密等価単純化器（`EvaluationCanonical` / `ParameterizedCanonical --preserve-knot-slots`、T8 Dead/ゼロ列枝刈り、深さ 2→1 厳密展開 `T101`〜`T103`・T86 冪等展開＋Telgarsky のこぎり波の正直な拒否、正スケーリング正規化・半球反転 `T104`・共線束統合・相殺キンク除去 `T105`・`+1.0` 正キャリアマージン、および最終 HI-SISM フェイルクローズド認証） |
| `src/nerune_lib_bridge.rs` | 単層・多層・多出力・滑らか活性化 `.ceru` 重みモジュール生成、実 Nerune Library（`src/nn/mlp.ceru`＋`vendor/quantelia/linalg.ceru`）の Cerune 4 実行経路（IR / MIR / SSA / VM）一括照合（`verify_deep_vec_model_on_nerune_library_four_routes` 含む）、および Python ゼロの Nerune ネイティブ学習ドライバ |
| `src/common_semantic_ir.rs` | Common Semantic IR v0.2.0（`nerune-common-semantic-ir-v1`）の独立 Pure Rust S2 Verifier（バイト厳密 SHA-256・過剰主張拒否コード＋ラベルフリー S2 自己監査純度ゲート `REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`・二択/Top-1/全語彙分布等価性の分離検証） |
| `src/overlay_bundle.rs` | `nerune-circuit-overlay-v1` バンドル一式の独立 Pure Rust 監査（マニフェスト＋全ファイル SHA-256・NPZ 内部テンソル構造・NEIR v2 検証・添付 S2 契約検証・任意ベース重みストリーミング SHA-256） |
| `src/bin/nerune_neir.rs` | 統合 CLI `nerune-neir`（IR 変換・3 階層テキスト IR・静的結合・89M バンドル監査・`verify-s2`・`verify-overlay`・`compile-deep`・`diff-verify`・`identifiability`・`verified-iwsp`・**`simplify`**） |
| `src/bundle.rs` | 成功・失敗両ケースの観測バンドル（`manifest.json`＋ケース別 JSON）出力 |
| `src/main.rs` | 成功 3 件＋意図した失敗 7 件（全 7 失敗分類を網羅）を実行し `target/observations_v0/` へ保存 |
| `tests/diff_verify_and_deep_tests.rs` | 任意深さ $L=3$・3 出力往復変換、SISM 連続領域差分検証、VeryDiff Margin Top-1、Theorem T8 CE3 拒否、および隠れ対称性 Jacobi SVD 監査の回帰テスト 6 本 |
| `tests/smooth_diff_verify_tests.rs` | `Softplus` / `SiLU` / `tanh-GELU` 厳密区間・微分・弦緩和、深層 3 クラス MVT Diff-IBP / Centered Smooth Diff-Zonotope＋Top-1 認証、準 Dead パッチ連続領域認証、および Read-Only `SwiGLU` 厳密相殺（`>10^5×`）・3× ノルムスパイク対比の回帰テスト 4 本 |
| `tests/looped_transformer_tests.rs` | 有界 `while` ループ HIR 往復＆非有界 `F2` 拒否、収縮的 ReLU/SiLU/GELU の $r$ ステップ差分検証＆動的 Exit Gate、DeepLoop 残差スケーリング発散防止、`unroll_relu_to_deep_mlp` 全構成厳密一致、および Verified-iWSP 異形状 SISM / `CE22` / **多出力 $m \ge 2$・深さ 3 CLI** 結合テスト 7 本 |
| `tests/ir_simplify_and_ce_tests.rs` | M1/M2 & Cycle 2 Track A 回帰テスト 8 本（実測 14B T5 `141 → 22` パラメータ・深さ `2 → 1`・隠れ対称性欠損 `97 → 0`・1-box SISM `3.97 → 2.61` タイト化、二層標準形 `--preserve-knot-slots` & HI-SISM による `T9`/`CE27` 認証、Telgarsky 深さ 2 保持、2D 対角 BnB フェイルクローズド差し戻し、`CE25` 弾性深さエイリアシング、`nerune-neir simplify` CLI 結合） |
| `tests/common_semantic_ir_tests.rs` | Common Semantic IR v0.2.0 独立 Rust 回帰テスト 4 本（GPT-2 IOI `24/24` vs `22/24`・全拒否コード・ラベルフリー S2 純度ゲート単変数/多変数検証・`parallel_3var` 3 変数並列契約・1 バイト改ざん検出・Python 記録済み **24 本**の S2 契約のクロス言語照合） |
| `tests/overlay_bundle_tests.rs` | `nerune-circuit-overlay-v1` 独立 Rust 監査テスト（合成バンドル・1 バイト改ざん・再署名済み過剰主張 S2 拒否・パストラバーサル拒否・ストリーミング SHA-256・実保存オーバーレイ 5 種） |
| `tests/bidirectional_tests.rs` | 自動回帰テスト 8 本（往復・部分コンパイル・Python 学習済みモデル・全 7 失敗分類・空 $E$ 拒否・実 Nerune Library 4 経路推論照合・Python ゼロ単層往復・2 層入れ子 `relu` HIR→NN・Python ゼロ 3 隠れ層予約 Dead 鎖部分コンパイル・**Tape AD / CE 4 経路＆Python ゼロ `GELU`/`Softplus`/`SiLU` 解析誤差上界付き部分コンパイル**） |
| `fixtures/export_python_fixtures.py` | 既存の Python 実験系で学習した 2 本の 1 隠れ層 ReLU MLP（区分線形モデル・曲線モデル）を JSON 書き出し |
| `observations_v0/` | 実行済み観測バンドル（`manifest.json` および全 10 ケースの詳細 JSON） |

---

## 2. 再現実行手順

Rust 1.98.0 環境がインストールされていれば、以下のコマンドで自動テストと観測バンドル生成をそのまま再現できます。

```powershell
# 1. 自動回帰テスト（往復・Python学習済みモデル・7失敗分類・空E拒否）
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml

# 2. Common Semantic IR v0.2.0 S2 契約・オーバーレイ監査・深層差分検証/識別可能性 CLI
cargo run --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- verify-s2 <path/to/s2_contract.json>
cargo run --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- verify-overlay <path/to/overlay_bundle_dir> [--check-base-weights]
cargo run --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- compile-deep --input <file.ceru> --fn <f1[,f2,...]> --out-neir <out.neir> [--out-source <recon.ceru>]
cargo run --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- diff-verify --lhs <a.neir> --rhs <b.neir> [--mode zonotope] [--radius 1.0] [--eps 1e-6]
cargo run --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- identifiability <file.neir> [--radius 1.0] [--probes 64]
cargo run --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- verified-iwsp --mode deep|looped --spec <spec.ceru> --spec-fn <name> --candidate <cand.ceru> --cand-fn <name> --lo <v0,...> --hi <v0,...> [--eps 1e-3] [--grid-n 3]
cargo run --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- simplify --input <file.ceru> --fn <name> --lo <v0,...> --hi <v0,...> [--out-source <simp.ceru>] [--audit-identifiability]

# 3. 全 10 ケースの結果を実験フォルダ内の target/observations_v0/ に保存
cargo run --locked --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-bidir-exp

# 4. （任意）Python 学習済みモデルフィクスチャの再生成
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/bidirectional_compiler/fixtures/export_python_fixtures.py
```

---

## 3. 受理する Cerune HIR サブセットと 7 種の明示的失敗分類

### 受理する純粋 1 層 CPWL サブセット

`src/hir_to_ir.rs` は `cerune_lang::compile_to_ir` が生成した型付き完了 HIR（`ir::Program`）を直接走査し、以下の純粋サブセットのみを受理します。

1. `f64` 引数のみを取り `f64` を返す純粋関数（`fn name(x0: f64, ..., x_{d-1}: f64) -> f64`）。
2. `f64` 型の局所変数束縛および再代入（`mut acc: f64 = ...; acc = acc + ...;`）。
3. 入力変数のアフィン結合（`+`, `-`, 単項 `-`, 定数倍 `*`, 非ゼロ定数除算 `/`）。
4. 同一 HIR 内で構造検証された純粋 `relu(z: f64) -> f64` ヘルパ呼び出し（`if z > 0.0 { return z; } return 0.0;`）。
5. 条件式 $z(x) > 0$ に厳密比例する連続インライン分岐（`if z > 0.0 { acc = acc + k * z; }`）。

### 7 種の明示的失敗分類（`FailureCategory`）

サブセット外の構文・表現不能関数・容量不足・適用不能パッチ・検証不能条件は、黙って近似や別戦略へフォールバックせず、以下の 7 分類と HIR `NodeId` / `Span` を添えて明示的に拒否します。

| 失敗分類（`FailureCategory`） | 意味 | 対応観測ケース |
| --- | --- | --- |
| `SourceSyntaxOrTypeError` | Cerune フロントエンドの構文・型エラー | `F1_fail_syntax_type_error` |
| `SourceExpressivenessOrUnsupportedConstruct` | Cerune として妥当だが純粋数値サブセット外（`while`/`for`、I/O、一般分岐など） | `F2_fail_unsupported_loop` |
| `IrRepresentationLimit` | 純粋数値関数だが 1 層 CPWL IR で厳密表現できない（双線形積 `x0 * x1`、入れ子 `relu(relu(...))`） | `F3_fail_nonlinear_product` |
| `MathematicalInexpressibility` | 連続な ReLU MLP では厳密表現不能な不連続関数（階段関数 `if x0 > 0.0 { return 1.0; }` など） | `F4_fail_discontinuous_step` |
| `BackendCapacityLimit` | 対象バックエンドの隠れユニット上限超過（必要ユニット数 > `max_hidden_units`） | `F5_fail_backend_capacity_limit` |
| `LoweringFailure` | 指定部分コンパイル戦略の前提不成立（未整列新規ヒンジへの `DirectBundlePatch` や Dead 枠不足など） | `S4_python_trained_curved_shattering_refusal` |
| `UnverifiableOrGuaranteeFailure` | 事前固定 $(E, I, B)$ の空 $E$/空 $I$（偽合格防止）や独立実行検証不能 | `F6_fail_empty_edit_region` |

---

### 保存済みの観測記録を Windows でも再生する

`observations_neir_v1/` では各ファイルを保存したときのバイト列から SHA-256 を計算しています。Git の自動改行変換で LF が CRLF に変わると、再生時にファイル名とハッシュの不一致が報告されます。このフォルダでは [.gitattributes](.gitattributes) で元のバイト列を保ちます。更新前の作業フォルダで不一致が続くときは、新しいチェックアウトでも同じ記録を確認できます。

```sh
cargo run --locked --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- replay experiments/bidirectional_compiler/observations_neir_v1/S1_roundtrip_direct_patch
```

## 4. 全 10 ケースの実測観測結果（`observations_v0/`）

次の表は Cerune `d9ff142b` で取得した記録です。現在の結果と比べるときは、それぞれのファイルで Cerune のコミットと入力を確認してください。保存先を指定する場合は `--bin nerune-bidir-exp` に続けて `-- 出力先` を渡します。

`observations_v0/manifest.json` に記録された全 10 ケース（成功 3 件・意図した失敗 7 件）の未丸め実測要約を以下に示します。

| Case ID | 経路 | 期待 / 結果 | 主な観測値（未丸め） |
| --- | --- | --- | --- |
| `S1_source_to_nn_roundtrip_and_edit` | Source → HIR → IR → NN → IR → Source → Edit → 3 戦略 | success / **success** | 3 経路 ID: `hir_vs_ir=2.22e-16`, `ir_vs_nn=0.00e0`, `hir_vs_nn=2.22e-16`。復元 Source ID: `4.44e-16`。編集 3 戦略すべて ID/OOD 合格（`full_recompile`・`DirectBundlePatch`: `E=0.00e0, I=0.00e0`, 変更 1 パラメータ；`CertifiedDeadAlloc`: `ID E=4.04e-17, I=0.00e0`, `OOD E=1.58e-16, I=0.00e0`, 変更 3 パラメータ） |
| `S2_inline_if_hinge_source` | インライン `if` 連続ヒンジ 2 段 → HIR → IR → NN | success / **success** | 3 経路 ID: `hir_vs_ir=1.11e-16`, `ir_vs_nn=0.00e0`, `hir_vs_nn=1.11e-16`（OOD も `MachinePrecision` / `ExactZero` で一致） |
| `S3_python_trained_hinge_reverse_and_edit` | Python 学習済み 3 ヒンジ ReLU MLP（$h=12$, `val_mae=1.57e-3`）→ 逆抽出 → Source 復元 → 編集 → 部分コンパイル | success / **success** | 復元 Source（`ExactPlanes`）ID: `hir_vs_nn=4.44e-16`。束単位編集（`Bundles` 粒度で `B4` の勾配を `+1.5`）→ `DirectBundlePatch`: `ID E=1.18e-5, I=0.00e0`, `OOD E=2.25e-5, I=0.00e0`（変更 3 パラメータ）；`CertifiedDeadAlloc`（自然 Dead ユニット 9 へ割当て）: `ID E=9.39e-6, I=0.00e0`, `OOD E=1.19e-5, I=0.00e0`（変更 4 パラメータ） |
| `S4_python_trained_curved_shattering_refusal` | Python 学習済み曲線 2D MLP（$h=16$, `val_mae=8.20e-3`）→ 逆抽出 → Source 復元 → 新規ヒンジ追加 → `DirectBundlePatch` | expected_failure / **failed** | 復元 Source（`ExactPlanes`）ID: `hir_vs_nn=4.44e-16`（代数自己整合性は維持）。一方で人間が追加した新規ヒンジへの `DirectBundlePatch` は `LoweringFailure` で明示拒否 |
| `F1_fail_syntax_type_error` | `return true;` 型不一致 | expected_failure / **failed** | `SourceSyntaxOrTypeError`（Cerune フロントエンドが拒否） |
| `F2_fail_unsupported_loop` | `while s < 3.0 { ... }` | expected_failure / **failed** | `SourceExpressivenessOrUnsupportedConstruct`（`hir_node_id=2`, `span=54..83`） |
| `F3_fail_nonlinear_product` | `return x0 * x1;` | expected_failure / **failed** | `IrRepresentationLimit`（`hir_node_id=1`, `span=42..49`） |
| `F4_fail_discontinuous_step` | `if x0 > 0.0 { return 1.0; } return 0.0;` | expected_failure / **failed** | `MathematicalInexpressibility`（`hir_node_id=0`, `span=30..57`） |
| `F5_fail_backend_capacity_limit` | 3 ヒンジ IR に対し `max_hidden_units=2` | expected_failure / **failed** | `BackendCapacityLimit`（必要 3 > 上限 2） |
| `F6_fail_empty_edit_region` | 認証定義域 `[-1, 1]^2` 外の境界 `x0 = 5.0` を編集 | expected_failure / **failed** | `UnverifiableOrGuaranteeFailure`（`n_e=0` を検出し偽合格を明示拒否） |

### Python 学習済みモデル（`S3`, `S4`）から確認された重要知見

1. **束近似の微小ズレと $I$ 領域の厳密不変性（`S3`）**:
   `S3` では、`ExactPlanes` 復元 Source が元モデルと `4.44e-16` で一致する一方、人間向けに束へまとめた `Bundles` 粒度 Source を編集すると、学習済みネットワーク内の微小な法線・オフセットばらつき（`B4` の 3 ユニット間オフセット幅 `1.66e-3` 等）に起因して $E$ 領域に `1.18e-5`（`DirectBundlePatch`）/ `9.39e-6`（`CertifiedDeadAlloc`）の差分が現れます。一方で、編集対象外の $I$ 領域は両手法とも **`0.00e0`（厳密ゼロ）** に保たれます。
2. **自然 Dead ユニットの ID 認証と OOD 境界（`S3`）**:
   `S3` の自然 Dead ユニット 9 は、ID 定義域 $[-1, 1]^2$ では $\|w_9\|_1 \cdot 1.0 + b_9 = 0.00774 - 0.00950 = -0.00176 < 0$ で数学的 Dead ですが、OOD 定義域 $[-2, 2]^2$ では $\|w_9\|_1 \cdot 2.0 + b_9 = +0.00599 > 0$ となりわずかに覚醒します（本ケースでは $x_0 > 1.4$ が $E$ 領域側に含まれたため $I$ 側漏洩は `0.00e0` でしたが、一般には自然 Dead 認証は認証定義域 ID のみに限定され、OOD では保証されません）。
3. **代数復元成功と人間意味編集拒否の分離（`S4`）**:
   曲線データで学習したモデル（Bundle Shattering 状態）でも、モデル自身の区分線形関数としての Source 復元自体は `4.44e-16` で厳密に成立します。しかし、人間が望む未整列な新規ヒンジ追加を `DirectBundlePatch` で適用しようとすると、暗黙に別戦略へ逃げず `LoweringFailure` として安全に拒否します。

---

## 5. 状態の厳密な区分（実装済み・検証済み・失敗・保証・経験・未知）

過大主張を避けるため、本ハーネスで確認された事項と未確認事項を以下の 6 区分で明示します。

| 区分 | 内容 |
| --- | --- |
| **実装済み** | 実 `cerune_lang::compile_to_ir` / `ir::Program` / `ir::text::emit` / `ir_executor::run` に直結した双方向最小 8 工程パイプライン、任意深さ $L \ge 1$・多出力 $m \ge 1$ 深層 HIR lowering＆Source 再構築、連続領域差分検証器（Naive IBP / Coupled Diff-IBP / SISM Differential Zonotope＋BnB＋VeryDiff Margin Top-1）、Theorem T8 `f64` 安全マージン深層 Dead 鎖認証、One-Sided Jacobi SVD 隠れ対称性監査器、7 分類診断、2 種の解析的部分コンパイル、観測バンドル出力 |
| **検証済み** | Rust 回帰テスト全 78 本（`cargo test --release` 全件合格：`ir_simplify` 14B T5 `141→22` 縮約・Telgarsky 正直拒否・`CE25` 弾性深さエイリアシング、`unroll_relu_to_deep_mlp`・`verified-iwsp` 異形状 SISM/`CE22`/CLI 結合、有界ループ HIR ⇄ Looped Transformer・$r$ ステップ差分検証・DeepLoop 安定性・Verified-iWSP、任意深さ $L=3$・3 出力往復変換の連続領域 SISM 認証、`Softplus`/`SiLU`/`tanh-GELU` 連続領域 MVT Diff-IBP / Centered Smooth Diff-Zonotope・Read-Only `SwiGLU` 厳密相殺＆3× スパイク監査、CE3 `5e-17` T8 拒否、隠れ対称性 Jacobi SVD 監査、単層・2 層・3 隠れ層予約 Dead 鎖、実 Nerune Library 4 経路推論照合、Common Semantic IR S2＆オーバーレイ独立監査を含む）および全 10 ケース観測バンドル `observations_v0/` |
| **意図した失敗（再現済み）** | 全 7 種の `FailureCategory` に対応する 7 ケース（`S4` および `F1`〜`F6`）が HIR `NodeId` / `Span` / 理由メッセージ付きで明示拒否されること、および CE3 `5e-17` 吸収モデルが T8 マージン認証で拒否されること |
| **数学的に保証されていること** | 抽象順序体上で、1 層・任意深さ $k$ の ReLU スキップ対 lowering（`T1`, `T4`, `T86`）、Coupled Diff-IBP（`T87`）、SISM 残差吸収（`T88`）、VeryDiff Margin Top-1（`T89`）、トロピカル分解（`T90`）、および丸め安全余裕 $\delta$ 付きの Dead 認証（`T8`）が Lean 4 カーネルで普遍証明済み。`diff_verify.rs` の連続領域検証は T8 外側丸めを用いて有界箱全体上の差分上界を健全に認証する |
| **経験的に確認されたこと** | 2D 格子評価点（ID 121 点・OOD 96 点）における機械精度一致（$\le 4.44 \times 10^{-16}$）、Python 学習済み MLP での束単位部分コンパイル、R1 差分検証（Coupled Diff-IBP が Naive IBP 比 241.1× タイト）、R2 深さ掃引（$L \ge 3$ で隠れ対称性 100%）、および Cerune 4 経路＋Paletta 6 経路暗号検証一致 |
| **未知・未対応（今後の課題）** | 一般の多層 $L \ge 2$ トロピカル多面体からの決定可能な標準形逆抽出（`OPEN-5`；`CE18` で非一意性を証明済み）、最適化ベースの近似書き戻し（別戦略として明示分離予定）、実 `cerune-lang` HIR 操作的意味論の Lean 4 結合（`OPEN-1`）、FloatLib `Binary 11 52` による Quantelia ビット厳密丸め証明（`OPEN-3`）、および Attention/Normalization を含む一般大規模モデルへの連続領域検証拡張 |
