# Nerune IR（NEIR）仕様書・JSON 形式統合整理・観測バンドル設計

本ドキュメントは、TorchLean 連携・Lean 4 形式検証・批判的監査の結果を踏まえ、**Nerune IR（NEIR / `.neir`）** の独立ファイル形式と、Nerune リポジトリ全体の JSON スキーマ群・観測バンドル・CLI/API・移行方針を定義します。

- JSON Schema 一式: [schemas/](../../schemas/neir.v1.schema.json)（8 本、Draft 2020-12）
- 参照実装（Parser / Printer / Verifier / Interpreter / CLI / Bundle）:
  - [neir.rs](../../experiments/bidirectional_compiler/src/neir.rs)
  - [neir_bundle.rs](../../experiments/bidirectional_compiler/src/neir_bundle.rs)
  - [nerune_neir.rs](../../experiments/bidirectional_compiler/src/bin/nerune_neir.rs)
  - Python 相互運用検証器: [neir_io.py](../../experiments/model_semantic_ir/neir_io.py)
- アーカイブ済み多ファイル観測バンドル: [observations_neir_v1/S1_roundtrip_direct_patch/](../../experiments/bidirectional_compiler/observations_neir_v1/S1_roundtrip_direct_patch/manifest.json)
- 形式検証・TorchLean 調査: [torchlean-formal-verification.ja.md](torchlean-formal-verification.ja.md)

---

## 1. 公式命名と責務の整理

| 名称 | 定義・責務 |
| --- | --- |
| **Model Semantic IR** | モデルの意味構造の抽出・表現・編集に関する**研究上の技術概念**（論文・研究ガイドで維持） |
| **Nerune IR（NEIR）** | Nerune における具体的な中間表現の実装・仕様名 |
| **`.neir`** | NEIR の独立ファイル拡張子（初期形式は決定論的正規化 UTF-8 JSON、`schema = "nerune-neir-v1"`） |
| **Nerune Compiler** | Source / Cerune HIR / NEIR / NN 間の変換・逆変換・Semantic Diff・コード生成・部分コンパイルを担当 |
| **Nerune Library** | Cerune 上の ML ライブラリ（Tensor・層・Tape AD・損失・Optimizer・学習）を担当 |
| **Nerune Verification** | 意味保存・編集契約 $(E, I, B)$・誤差上界・ハッシュ拘束証明書・Lean 4 / TorchLean 形式検証を担当 |

> [!NOTE]
> 過去の研究記録（Phase 1〜5c ガイド・`observations_v0/`）や既存 Rust 内部型 `ModelSemanticIR` は後方互換のため破壊せず維持し、NEIR v1（`NeirDocument`）との無損失相互変換および `migrate` コマンドを提供します。

---

## 2. 既存実装・成果物の棚卸し

リポジトリ全体と Cerune / Quantelia の既存表現・JSON・観測成果物を調査した整理表です。

| 領域 | 既存形式・主なファイル | 役割 | 重複・相違点・問題点 | NEIR 統合後の方針 |
| --- | --- | --- | --- | --- |
| **Cerune 本体（`.ceir`・観測バンドル）** | `cerune-observation-v1/v3/v4`, `program.ceir`, `manifest.json` (`Cerune/src/observation_bundle.rs`) | 単一フロントエンド実行から HIR/MIR/SSA/LIR/ASM を決定論保存（日時・絶対パス不含、新規ディレクトリのみ、`manifest.json` 最後書込み、観測専用で loader なし） | 観測専用であり入力形式ではない | 決定論・非上書き・`manifest.json` 最後書込み・`transformations` / `artifact_inputs` の思想を `nerune-observation-v1` に継承しつつ、`.neir` は**入出力可能な独立中間成果物**とする |
| **Rust 双方向コンパイラ（既存）** | `ModelSemanticIR`, `ReLUMLP`, `DeepReLUMLP`, `SmoothMLP`, `observations_v0/*.json`, `fixtures/*.json` | 1 ケース＝1 巨大 JSON（`CaseObservation`）に Source・IR・モデル・検証を丸ごと内包。`domain.kind = "hypercube"`、SHA-256 拘束なし | `.neir` 単体での読込・実行・再利用ができず、証明書と成果物のすり替え検出がなかった | `observations_v0/` は無破壊維持。新形式 `nerune-observation-v1` は独立ファイル群＋SHA-256 拘束に分離し、`migrate` で無損失移行 |
| **Cerune 製 Nerune Library** | `src/semantic_ir.ceru` (`SemanticIRv2`, `ReLUMLP`), `src/nn/`, `src/train/`, `src/autograd/tape.ceru` | Cerune 言語内の実行可能データ構造（`MLPModel`, `DenseLayer`, `freeze_mask`, `RngState`, `Tape`） | Cerune 言語固有のフラット配列表現であり、永続化 JSON 形式を持たない | 言語固有内部構造として維持し、交換時は `.model.json` (`nerune-model-v1`) / `.neir` (`nerune-neir-v1`) と `nerune_lib_bridge` 経由で接続 |
| **Quantelia** | `vendor/quantelia/{linalg,interval,error_tier,tensor_f64}.ceru`, `SYNC_ORIGIN.json` | ML 非依存の数値プリミティブ（bias-first 左畳み込み `matvec_affine_f64`・初等関数多項式・誤差階層） | 汎用数値基盤でありモデル表現を持たない | 責務分離を維持。NEIR の `accumulation_order = "bias_first_left_fold"` で Quantelia の評価順序と整合 |
| **Python 研究実験（Phase 1〜5c）** | `experiments/model_semantic_ir/observations_phase*.json` | 実験統計・アブレーション・対照実験の観測記録 | 実験専用集計 JSON であり、コンパイラ入力 IR ではない | 研究観測記録として凍結維持し、独立した Python NEIR 検証・実行器 [neir_io.py](../../experiments/model_semantic_ir/neir_io.py) を追加 |
| **Lean 4 形式検証実験** | `experiments/formal_verification/NeruneVerify/*.lean`, `observations_formal_v0.json` | Lean 4.36.0 ゼロ依存 18 定理＋3 反例＋5 未解決証明義務 | 以前は Rust バンドルとの自動リンクファイルがなかった | 観測バンドル内に `proof_obligations.lean`（SHA-256 拘束コメント＋`NeruneVerify` import・ゼロ `sorry`）を生成し Lean 4 で型検査 |

---

## 3. NEIR v1（`.neir`）の独立ファイル形式と意味論

### 3.1 初期形式に JSON を採用した理由

1. **IEEE-754 `f64` の厳密なラウンドトリップ**: Rust (`serde_json`) / Python (`json`) の最短十進表現により有限 `f64` がビット精度で往復一致する。
2. **多言語・ツール間の中立性**: Rust / Python / Cerune / Lean ツールチェーン / JSON Schema / 人間・AI エージェントのすべてが追加パーサ実装なしで読解・検査できる。
3. **独自テキスト構文・バイナリ形式の判断**: 現時点のモデル規模（数十〜数千パラメータ）では JSON の可読性・差分検証性・監査容易性が圧倒的に有利。大規模重みのバイナリ外部化（例: `.neir` + 外部重みチャンク）は将来プロファイリングで必要性が実証された段階で拡張する。

### 3.2 `ExactPlanes` と `Bundles` の意味分離・共通 IR とバックエンド固有情報の整理

- **共通 IR（`.neir` に表現する情報）**:
  - 関数シグネチャ（`name`, `input_dim`, `output_dim=1`, `param_names`）
  - 定義域（`kind="l_inf_box"`, `dim`, `radius > 0`, `outside_status="unknown"`）
  - 数値・実行意味論（`precision="ieee754_binary64"`, `accumulation_order="bias_first_left_fold"`, `active_representation="exact_planes" | "bundles"`, `bundle_approx_error_bound`）
  - `body`（`global_a`, `global_b`, `planes`, `bundles`, `reserved_lanes` + 安全余裕 $\delta$ + 認証方式、`unit_state_counts`, `negligible_error_upper_bound`）
  - `guarantees`（主張水準・定義域スコープ・形式証明状態・未解決証明義務一覧）
  - `provenance`（生成元・入力ダイジェスト・変換履歴 `history`）と `content_digest_sha256`
- **バックエンド固有情報（`.model.json` 側へ分離）**:
  - 層構成・重み・バイアス・活性化パラメータ（`ReLU` / `Softplus(beta)` / `SiLU` / `GELU`）・`freeze_mask`・学習メタデータ（seed/optimizer/loss/epochs）・予約レーンおよび `deep_dead_chains`
- **`ExactPlanes` vs `Bundles` の厳密な区別**:
  - `active_representation = "exact_planes"` は個別平面の厳密和、`active_representation = "bundles"` は束圧縮表現であり、`bundle_approx_error_bound` に圧縮誤差上界を明示する。
  - `max_cos_spread > 1e-11` または `max_offset_spread > 1e-11` の束を `active_representation = "bundles"` として持ちながら `claimed_level = "analytic_exact"` を主張する `.neir` は **Verifier が自動的に拒否・水準引下げ** する。
- **NEIR v2（`nerune-neir-v2`, [neir.v2.schema.json](../../schemas/neir.v2.schema.json), [neir_v2.rs](../../experiments/bidirectional_compiler/src/neir_v2.rs)）で実装済み**:
  - `cpwl_multi_output`: 多出力（`output_dim >= 1`）1 層 CPWL（分類器 MLP 等）。Theorem T8 安全マージン付き抽出・解析的 lowering・ベクトル出力独立 Interpreter に対応。
  - `cpwl_deep_dag`: 任意深さ（$L \ge 2$）のトポロジカル DAG（`Input` / `Affine` / `ReLU` / 残差 `Add` / 結合 `Concat`）と IBP 予約 Dead 鎖記録。サイクル・前方参照や滑らか活性化混入を Verifier で拒否。
  - `smooth_hybrid`: `Softplus(beta)` / `SiLU` / `GELU` / `Sigmoid` / `Tanh` を含む DAG 表現と明示的誤差上界 `approx_error_bound`・`sharpness_gamma`（`analytic_exact` の過大主張は Verifier が自動拒否）。
  - `nerune-neir` CLI の `inspect` / `verify` / `eval` は v1/v2 を自動判別し、`upgrade-v2` で v1 から v2 へ無損失アップグレード可能。Python 側 [neir_io.py](../../experiments/model_semantic_ir/neir_io.py) にも独立 Verifier・ベクトル出力 Interpreter を実装済み。
- **次段の拡張予定（`tensor_graph` — VAE / GAN / Diffusion / Transformer 向け・未実装・明示的拒否）**:
  - 多次元 Tensor 形状・`LayerNorm` / `RMSNorm`・`MatMul` / `ScaledDotProductAttention`・`Conv`・確率ノード（VAE 再パラメータ化・Diffusion ノイズスケジュール）は `tensor_graph` として予約し、実装されるまで暗黙近似せず即座に拒否する。

---

## 4. 責務別 JSON スキーマ群（8 本）

すべての JSON を無理に単一ファイルへ統合せず、以下の 8 スキーマへ責務分離しました（すべて `schemas/` に Draft 2020-12 形式で配置）。

| スキーマ名 | ファイル例 | スキーマ定義 | 主な責務・参照拘束 |
| --- | --- | --- | --- |
| `nerune-neir-v1` | `*.neir` | [neir.v1.schema.json](../../schemas/neir.v1.schema.json) | 独立 NEIR 本体。`content_digest_sha256` による自己整合・出自履歴 |
| `nerune-model-v1` | `*.model.json` | [model.v1.schema.json](../../schemas/model.v1.schema.json) | 言語中立モデル重み・活性化（ReLU/DeepReLU/Smooth）・学習/予約メタデータ |
| `nerune-semantic-diff-v1` | `semantic_diff.json` | [semantic_diff.v1.schema.json](../../schemas/semantic_diff.v1.schema.json) | NEIR 間の意味差分。`orig_neir_digest_sha256` と `edited_neir_digest_sha256` に拘束 |
| `nerune-edit-contract-v1` | `edit_contract.json` | [edit_contract.v1.schema.json](../../schemas/edit_contract.v1.schema.json) | 事前凍結 $(E, I, B)$ 編集契約・許容誤差・OOD 状態（`unknown_empirical_only`） |
| `nerune-verification-v1` | `verification.json` | [verification.v1.schema.json](../../schemas/verification.v1.schema.json) | 3 経路一致・ID/OOD $(E, I, B)$・NEIR 構造検証結果（経験的有限格子検証と明記） |
| `nerune-certificate-v1` | `certificate.json` | [certificate.v1.schema.json](../../schemas/certificate.v1.schema.json) | Dead ユニットの定理 T8 安全余裕 $\delta$ 証明書・Lean 定理 ID・未解決義務。**NEIR・モデル・編集契約の SHA-256 に拘束** |
| `nerune-diagnostics-v1` | `diagnostics.json` | [diagnostics.v1.schema.json](../../schemas/diagnostics.v1.schema.json) | 7 失敗分類の診断情報・拒否理由・反例記録 |
| `nerune-observation-v1` | `manifest.json` | [manifest.v1.schema.json](../../schemas/manifest.v1.schema.json) | バンドル全成果物の相対パス・役割・スキーマ・ファイル SHA-256・変換系譜 |

---

## 5. 数値表現と保証水準の厳密化

1. **IEEE-754 `f64` 保存と拒否規則**:
   - `NaN`、`+Infinity`、`-Infinity` は Parser・Verifier・Interpreter すべてで即座に拒否。
   - `-0.0` は出力時に `+0.0` へ正規化し、入力側に非正規化 `-0.0` が混入した場合は Verifier が拒否。
2. **評価順序とクロス言語意味論**:
   - Rust (`NeirDocument::evaluate_one`)・Python (`neir_io.evaluate_neir_one`)・Cerune / Quantelia (`matvec_affine_f64`) はいずれも **`bias_first_left_fold`**（`acc = b; for j { acc += w[j] * x[j] }`）に統一。
   - Lean 4（`NeruneVerify`）は抽象順序体 $F$ 上の**実数代数意味論**（非可算連続空間に対する全称証明）を扱い、浮動小数点丸め誤差との橋渡しは定理 **T8**（`rounded_dead_cert_margin_sound`: $R\|w\|_1 + b \le -\delta$）および未解決義務 **OPEN-3**（`FloatLib Binary 11 52`）で明示的に分離。
3. **埋め込み保証ラベルの不信原則（Anti-Trust Verification）**:
   - `.neir` 内の `guarantees.claimed_level` や `certificate.json` 内の `margin_satisfied` は**読込時に一切無条件信用しない**。
   - Verifier は SHA-256・単位法線・束スプレッド・`negligible_error_upper_bound`・モデル実重みに対する安全余裕 $\delta$（AUDIT-1 対策）を毎回再計算し、矛盾・改ざん・対象成果物ハッシュ不一致があれば**即座に拒否または水準引下げ**する。
4. **定義域内（ID）と定義域外（OOD）の区別**:
   - `domain.outside_status = "unknown"` および `guarantees.outside_domain_guarantee = "none_unknown"` を強制し、OOD での評価結果は経験的参考値としてのみ扱う（Lean 反例 **CE1** で ID-Dead の OOD 再発火を証明済み）。

---

## 6. 多ファイル観測バンドル（`nerune-observation-v1`）

`nerune-neir bundle` は新規ディレクトリのみを受け付け（既存ディレクトリの上書きを拒否）、全成果物をメモリ上で生成した後にファイルへ書き出し、最後に `manifest.json` を書き出します。

- `original.ceru` / `original.ceir`（実 Cerune HIR テキスト）
- `original.neir` / `original.model.json` / `extracted.neir` / `reconstructed.ceru`
- `edited.ceru` / `edited.neir` / `semantic_diff.json` / `edit_contract.json` / `patched.model.json`
- `verification.json` / `certificate.json` / `diagnostics.json` / `proof_obligations.lean`
- `manifest.json`（全 15 成果物の SHA-256 と 8 段変換系譜 `transformations` / `artifact_inputs`）

失敗ケース（例: `F3` 非線形積 `x0 * x1`）でも `original.ceru` + `diagnostics.json` + `manifest.json`（`outcome = "expected_failure"`）を保存し、`replay` で検証できます。

---

## 7. `nerune-neir` CLI・API リファレンス

`experiments/bidirectional_compiler/` から以下の 12 サブコマンドを実行できます（現時点の対象バックエンドは単層スカラー出力 CPWL ReLU MLP であり、多層・滑らか活性化の自動 `.neir` 抽出は今後の拡張範囲です）。

```sh
# 1. Cerune Source / HIR -> .neir
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- \
  from-source --input experiments/bidirectional_compiler/fixtures/s1_orig.ceru --fn model_fn --out /tmp/orig.neir

# 2. .neir の閲覧・独立実行・検証
nerune-neir inspect /tmp/orig.neir
nerune-neir eval /tmp/orig.neir --point 0.5,0.6 --mode exact_planes
nerune-neir verify /tmp/orig.neir [--certificate cert.json --model orig.model.json --edit-contract ec.json]

# 3. .neir -> .model.json / .model.json -> .neir / .neir -> reconstructed.ceru
nerune-neir to-model /tmp/orig.neir --out /tmp/orig.model.json
nerune-neir extract --model /tmp/orig.model.json --fn model_fn --out /tmp/extracted.neir
nerune-neir to-source /tmp/extracted.neir --out /tmp/reconstructed.ceru

# 4. NEIR 間 Semantic Diff & 部分コンパイル
nerune-neir diff --orig /tmp/extracted.neir --edited /tmp/edited.neir --out /tmp/diff.json
nerune-neir patch --model /tmp/orig.model.json --orig-neir /tmp/extracted.neir --edited-neir /tmp/edited.neir \
  --strategy direct --out-model /tmp/patched.model.json --out-contract /tmp/ec.json --out-verify /tmp/ver.json

# 5. 多ファイル観測バンドル生成 & 改ざん検出付き再現検証
nerune-neir bundle --source fixtures/s1_orig.ceru --edited fixtures/s1_edited.ceru --fn model_fn --out-dir /tmp/bundle_s1
nerune-neir replay /tmp/bundle_s1

# 6. 旧形式からの無損失移行（存在しない情報は補完せず null 維持）
nerune-neir migrate --legacy-ir legacy_semantic_ir.json --out migrated.neir
nerune-neir migrate --legacy-fixture experiments/bidirectional_compiler/fixtures/python_trained_hinge_2d.json --out migrated.model.json
```

---

## 8. 検証済み事項・数学的保証・経験的確証・未対応事項の区別

| 区分 | 内容 |
| --- | --- |
| **数学的に全称証明済み（Lean 4.36.0 `NeruneVerify`）** | 18 定理（T1〜T14: 単層/2 層 lowering・$\mathbb{R}_+^*$ 正規化・4 種ユニット分類・IBP・任意深さ $L$ 予約チェーン・安全余裕 $\delta$・$E/I/B$ 契約・削除ヒンジ打消し・SiLU/tanh-GELU 反射対称性・`SmoothActCert` 条件付き誤差上界）＋3 反例（CE1〜CE3）、`sorryAx`/独自公理ゼロ |
| **実装・統合テスト検証済み（経験的・構造的）** | `.neir` 保存/再読込・決定論シリアライズ・独立 Interpreter・Source⇄HIR⇄NEIR⇄NN・Cerune 4 経路一致・部分コンパイル（Direct/DeadAlloc/削除ヒンジ）・15 ファイル観測バンドル生成＆改ざん検出 `replay`・Rust⇄Python SHA-256 & 数値一致・Lean `proof_obligations.lean` 型検査・不正入力/過大主張/証明書不一致/AUDIT-1 偽装の拒否・レガシー無損失移行 |
| **未解決の証明義務・未実装（明示的に未証明・未対応）** | OPEN-1（Cerune 実 HIR/Source 意味論↔NEIR）、OPEN-2（Mathlib 超越関数 `SmoothActCert ℝ`・導関数）、OPEN-3（`FloatLib Binary 11 52` による bias-first 丸め誤差・Quantelia 初等関数誤差）、OPEN-4（Cerune 4 経路 `f64` 普遍等価性）、OPEN-5（$L \ge 2$ 逆抽出標準形）、Tape AD の形式証明、`cpwl_deep_dag` / `smooth_hybrid` / `tensor_graph` / 多出力（`output_dim > 1`）の `.neir` エンコーディング |
