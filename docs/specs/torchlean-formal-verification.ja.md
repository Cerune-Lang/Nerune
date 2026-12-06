# TorchLean 連携調査・変換境界監査・形式検証設計

本ドキュメントは、[TorchLean](https://github.com/lean-dojo/TorchLean)（[論文 arXiv:2602.22631](https://arxiv.org/abs/2602.22631) / [Docs](https://lean-dojo.github.io/TorchLean/)）およびその浮動小数点基盤 [FloatLib](https://github.com/lean-dojo/FloatLib) をソースコード水準で直接調査し、既存の Cerune Lean 検証基盤および Quantelia との責務分離を維持しつつ、Nerune のコンパイラ・検証基盤へ適用した結果をまとめたものです。

- 独立 Lean 4 検証実験パッケージ: [experiments/formal_verification/README.md](../../experiments/formal_verification/README.md)
- 形式検証観測バンドル: [experiments/formal_verification/observations_formal_v0.json](../../experiments/formal_verification/observations_formal_v0.json)

---

## 1. TorchLean / FloatLib の一次ソース調査結果

`lean-dojo/TorchLean` および `lean-dojo/FloatLib` の主要ファイル（`lean-toolchain`, `lakefile.lean`, `LICENSE`, `Tensor/Datatype.lean`, `NN/Layer/Activation.lean`, `Verify/CROWN/Activation/IBP.lean`, `Verify/CROWN/FlatBox/Softplus.lean`, `Verify/CROWN/BoundOps/Binary32.lean`, `Verify/RuntimeApprox/README.md`, `docs/TRUST_BOUNDARIES.md`）を確認した結果は次の通りです。

| 確認項目 | TorchLean / FloatLib の実態 | Nerune / Cerune / Quantelia との関係 |
| --- | --- | --- |
| **ライセンス** | `TorchLean`: MIT、`FloatLib`: MIT | Nerune（`MIT OR Apache-2.0`）と完全に互換 |
| **Lean ツールチェーン** | `leanprover/lean4:v4.36.0` | Cerune 既存基盤（`Cerune/experiments/lean/`）は `v4.34.1`（外部依存なし）。Nerune 独立検証パッケージは TorchLean と同一の `v4.36.0` を採用し、Cerune 側には影響させない |
| **依存関係** | `mathlib4 @ v4.36.0`, `FloatLib @ v4.1.0`, `doc-gen4 @ v4.36.0`, C CPU カーネル (`torchlean_tensor_cpu`), 任意の LibTorch/CUDA FFI | 巨大依存を Nerune コアや Cerune に直結せず、Nerune はまずゼロ依存の高速代数カーネル検証（数秒）を構築し、Mathlib / FloatLib 連携は独立アダプタ層に隔離する |
| **`f64` 対応状況** | `TorchLean.Tensor` 自体は `Float` (`FloatArray` = `binary64`), `Float32`, `Real`, `ExecFloat.Binary` をサポート。**しかし組込みの実行可能証明書チェッカー（`CROWN.BoundOps.Binary32`, `NumericalCertificate`, `FP32`）は `ExecFloat.Binary 8 23`（`f32`）固定**。一方 `FloatLib` の `BoundOps.configured` と `Verify.RuntimeApprox.NF` は精度パラメトリックであり、`ExecFloat.Binary 11 52`（`binary64`）へインスタンス化可能 | Nerune / Quantelia は全編 `f64`（`binary64`）。TorchLean の `Binary32` チェッカーへ素朴に `f64 → f32` キャストすると約 $10^{-7}$ の量子化ドリフトが入り**変換境界が不健全になる**。外向き丸め区間変換か、`FloatLib` の `Binary 11 52` インスタンス化が必須 |
| **評価順序（結合順序）** | `TorchLean.Tensor.Linear.forward` は内積後にバイアスを加算（`sum + bias`、bias-last）。一方 `Arithmetic.linear` は bias-first、`NumericalCertificate` は `fixed .leftFold` を要求 | Quantelia `matvec_affine_f64` は `acc = bias[r]` から左畳み込み（bias-first）で加算する。ULP / ビット水準の証明では bias-first 左畳み込みへの整合が不可欠 |
| **テンソル構造** | 形状添字付き `Tensor α s`（内部は row-major 配列） | Quantelia / Nerune はフラットな 1 次元 row-major 配列（`out_dim * in_dim`）。境界アダプタで形状平坦化の全単射を明示する必要がある |
| **活性化・IBP・丸め解析** | `Activation.Kind.geluTanh` は Nerune の tanh-GELU 式と一致。ただし `CROWN.Activation.IBP`（`mapMinmax_sound_real`）は**単調活性化のみ**（非単調な SiLU / GELU の負の谷は未対応）。`CROWN.FlatBox.Softplus` は $\beta=1$ かつ緩い `+1` 上界のみ（厳密な $\ln 2 / \beta$ より緩い）。さらに `RuntimeApprox/README.md` 自身が `Op.gelu [tanh backward]` の自動丸め解析が heartbeat 上限で失敗すると報告 | ReLU IBP・単調活性化は再利用候補。一方、SiLU / tanh-GELU の非単調誤差上界や $\beta \neq 1$ の Softplus には、Nerune 独自の `SmoothActCert` 契約と反射対称性定理（T12〜T14）が必要 |

---

## 2. Cerune・Quantelia・Nerune 間の責務分離

| レイヤ | 検証責務（既存を維持） | Lean 環境 |
| --- | --- | --- |
| **Cerune (`Cerune/experiments/lean/`)** | 言語意味論（現在は `u8` 演算・制御構文・4 実行経路の言語側健全性） | Lean `v4.34.1`（変更しない） |
| **Quantelia** | ML 非依存の汎用線形代数・初等関数（`exp_f64`, `ln_f64`, `tanh_f64`）・区間演算・誤差階層（将来的に `FloatLib Binary 11 52` と接続する基礎演算の仕様側） | 数値仕様・純 Cerune 実装 |
| **Nerune (`experiments/formal_verification/`)** | Model Semantic IR・双方向コンパイラ・Dead ユニット/深層チェーン認証・編集契約 $(E, I, B)$・IBP/滑らか活性化の誤差上界 | Lean `v4.36.0`（ゼロ外部依存、TorchLean と同版） |
| **将来の TorchLean / FloatLib アダプタ（Opt-in）** | `SmoothActCert ℝ` の Mathlib 超越関数証明（OPEN-2）と `FloatLib Binary 11 52` による `f64` 外向き丸め証明書生成（OPEN-3） | Lean `v4.36.0` + `FloatLib` / `Mathlib` |

---

## 3. 既存 AI 生成コードの批判的監査と発見・修正

既存実装を無条件に正しいと仮定せず監査した結果、**5 件の具体的問題・境界条件**を特定し、うち **2 件の実装バグを修正＋回帰テスト追加**、**1 件の重大な浮動小数点反例を数理証明＋実行可能反例として記録**しました。

| ID | 重大度 | 対象 | 発見内容 | 対応状況 |
| --- | --- | --- | --- | --- |
| **AUDIT-1** | 高 | `nn_to_ir.rs`, `deep_model.rs` | Dead ユニットの $L_1$/IBP 認証が IEEE-754 `f64` 最近接丸めの `upper <= 0.0` を安全余裕なしで判定。反例 `w = [1.0, 1e-16, 1e-16], b = -1.0, R = 1.0` では `R * l1 + b == 0.0 <= 0.0` と誤認証するが、Quantelia 型 bias-first 順伝播は `x = [1, 1, 1]` で `+2.0e-16 > 0` を出力して発火する | Lean 定理 **T8**（`rounded_dead_cert_margin_sound`）で安全余裕条件 $R\|w\|_1 + b \le -\delta$ を機械証明、反例 **CE3** および `run_audit.py` の実行可能反例として記録 |
| **AUDIT-2** | 中 | `smooth_model.rs:52` | tanh-GELU の負の谷の極値点に、誤って **erf-GELU の極値点** `-0.7517915241485562` を使用していたため、真の極値点 `-0.75246142121225545` の絶対値ピークを約 `9.37e-8` 過小評価していた | **修正済み**（`smooth_model.rs` を厳密な tanh-GELU 極値点 `-0.75246142121225545` へ修正し、統合テスト 8/8 通過） |
| **AUDIT-3** | 高 | `partial_patch.rs::diff_semantic_ir` | 編集前 IR に存在し編集後 IR から削除された境界平面（`matched_orig[i] == false`）を黙殺してパッチ操作を出さず、ヒンジ削除時の編集契約 $(E, I, B)$ を破っていた | **修正済み**（`ScaleSlope { delta_slope: -ob.total_output_slope }` を生成するよう修正、Lean 定理 **T11** 証明＋`bidirectional_tests.rs` に削除ヒンジ回帰テスト追加、8/8 通過） |
| **AUDIT-4** | 中 | `partial_patch.rs`, `deep_model.rs` | ID 領域 $R_{\mathrm{ID}}$ で認証された Dead ユニットは OOD 領域 $R > R_{\mathrm{ID}}$ では再発火し得る | Lean 反例 **CE1** と数値反例で明示的に境界条件を定式化 |
| **AUDIT-5** | 低〜中 | `tape.ceru`, `loss.ceru`, `vendor/quantelia/src/linalg.ceru` | `tape_ln(x <= 0)`、`softmax_f64([])` の未検査前提、および Quantelia `exp_f64` の `[-708, 709]` クランプによる超越恒等式の有効域制限 | ドメイン前提条件として `observations_formal_v0.json` に記録 |

---

## 4. 優先課題 1〜6 の達成状況と未解決の証明義務

| 優先課題 | 全称証明済み（Lean 4.36.0・ゼロ `sorry`） | 有限格子テスト済み（Rust / Cerune 4 経路） | 未解決の証明義務（未証明） |
| --- | --- | --- | --- |
| **1. HIR → Semantic IR → NN** | **T1**（単層 lowering 全域等価）、**T4**（2 層入れ子 ReLU スキップ対全域等価） | 8 統合テスト（Cerune 実 HIR 経由・4 経路一致） | **OPEN-1**（Cerune 実構文/HIR 評価意味論 ↔ SemanticIR）、**OPEN-4**（4 経路 `f64` 等価性） |
| **2. NN → Semantic IR → Source** | **T2**（$\mathbb{R}_+^*$ 正スケーリング不変性）、**T3a〜d**（4 種ユニット分類の全域健全性） | ラウンドトリップ 0 誤差テスト（有限格子） | **OPEN-1**（Source 生成文字列の意味論）、**OPEN-5**（$L \ge 2$ 逆抽出の非一意性・標準形） |
| **3. 単層・多層 Dead / 予約チェーン** | **T3a**, **T6**（IBP Dead 認証）、**T7a/b**（任意深さ $L$ 列隔離パススルー帰納証明＋読出し厳密性） | 3 隠れ層 Python ゼロ学習→チェーンパッチテスト | **OPEN-3**（`f64` 外向き丸め IBP での認証） |
| **4. 部分コンパイル編集契約 $(E, I, B)$** | **T9**（`DirectBundlePatch`）、**T10**（`CertifiedDeadAlloc`）、**T11**（削除ヒンジ打消し） | 直接パッチ・Dead 割当・削除ヒンジの回帰テスト | **OPEN-3**（丸め誤差込みの $I$ 領域微小漏洩上界） |
| **5. IBP 健全性と浮動小数点丸め誤差** | **T5**（Affine+ReLU IBP 健全性）、**T8**（安全余裕 $\delta$ による有限精度 Dead 保証）、**CE3**（ゼロ余裕の反例） | 3 層 IBP 検証・IEEE-754 `f64` 数値反例実行 | **OPEN-3**（`FloatLib Binary 11 52` による bias-first `matvec_affine_f64` と多項式初等関数の厳密 ULP 誤差証明） |
| **6. Softplus / SiLU / GELU 近似誤差と導関数** | **T12**（SiLU / tanh-GELU の $\varphi(z)-z=\varphi(-z)$ 反射対称性）、**T13/T14**（`SmoothActCert` 条件付きの普遍的 $I_\varepsilon / E_\varepsilon$ 誤差上界） | Softplus / SiLU / tanh-GELU の有限格子誤差上界テスト（AUDIT-2 修正後） | **OPEN-2**（Mathlib 上での具体的超越関数 `SmoothActCert ℝ` および導関数 `HasDerivAt` 証明） |

---

## 5. 次フェーズの推奨ロードマップ（TorchLean / FloatLib 連携）

1. **短期的（Nerune 側で即適用可能）**:
   - `nn_to_ir.rs` / `deep_model.rs` の Dead 認証に定理 **T8** に基づく安全余裕 $\delta$（または `f64` 外向き丸め区間演算）を導入する。
2. **中期的（Opt-in `FloatLib Binary 11 52` アダプタ）**:
   - TorchLean の `Binary32` を流用せず、`FloatLib` の `BoundOps.configured` を `ExecFloat.Binary 11 52` + bias-first 左畳み込みでインスタンス化し、OPEN-3（IBP と Quantelia 内積丸め誤差）を機械証明する。
3. **長期的（Mathlib 超越関数・Cerune 意味論接続）**:
   - `SmoothActCert ℝ` を Mathlib の `Real.exp` / `Real.log` / `Real.tanh` と `HasDerivAt` で具体化して OPEN-2 を閉じ、Cerune 側 `experiments/lean/` の `f64` 意味論拡張と接続して OPEN-1 / OPEN-4 に取り組む。
