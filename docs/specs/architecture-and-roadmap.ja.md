# Nerune 全体アーキテクチャ・責務分離・二系統ロードマップ

[文書一覧へ戻る](../README.md) | [人間向け技術ガイド](../guide/README.ja.md) | [Model Semantic IR 研究設計](../archive/model-semantic-ir-research-design.ja.md)

本書は、Phase 1〜5c の Model Semantic IR 研究および Quantelia への汎用数値基盤切り出しを踏まえ、**Nerune プロジェクト全体の論理的な責務分離、既存コードの対応関係、Cerune 本体基盤の再利用範囲、Quantelia との重複整理方針、および 2 系統の独立ロードマップ**を定義する設計文書です。

---

## 1. 基本方針：機械学習ライブラリとしての責務を維持し、双方向コンパイラ責務と共存させる

Model Semantic IR の研究により、Nerune には従来の機械学習ライブラリとしての責務に加え、学習済みモデルの意味抽出・編集・部分コンパイルを担う双方向コンパイラ的な責務が生じました。

しかし、**従来の機械学習ライブラリ（モデル定義・推論・Autograd・Optimizer・学習処理）の開発目的を破棄したり、コンパイラへ全面的に置き換えたりはしません**。当面は Nerune を 1 つのプロジェクトとして維持し、物理的なリポジトリ分割や大規模なファイル移動を先行条件にせず、内部の論理的な責務境界を明確にすることを優先します。

> **仮称に関する注記**：本書で用いる `Nerune Library`、`Nerune Model Semantic IR`、`Nerune Compiler`、`Nerune Verification`、`Nerune Experiments` の名称は**論理的な責務を示す仮称**であり、現時点で同名の物理ディレクトリや別リポジトリへの分割を強制するものではありません。

---

## 2. エコシステム全体における 7 つの論理的責務

Cerune エコシステム全体で、次の 7 つの論理的責務を明確に区別します。

```mermaid
flowchart TB
    subgraph Ext["外部基盤プロジェクト"]
        Cerune["Cerune<br/>汎用言語・Source意味論・HIR・独立実行器・観測bundle"]
        Quantelia["Quantelia<br/>ML非依存の汎用数値計算・Tensor・線形代数・区間演算・誤差階層"]
    end

    subgraph Nerune["Nerune（単一プロジェクト内の 5 論理責務）"]
        Lib["Nerune Library<br/>共通モデル表現・NN層・推論・Autograd・Optimizer・学習"]
        IR["Nerune Model Semantic IR<br/>意味表現・独立評価・正規化・意味編集・出自・保証・不確実性"]
        Comp["Nerune Compiler<br/>HIR↔IR接続・意味抽出・Source復元・NN生成・既存モデル部分コンパイル"]
        Ver["Nerune Verification<br/>意味保存・編集契約・E/I/B反証・独立実行比較"]
        Exp["Nerune Experiments<br/>研究実験・観測JSON・失敗分類・再現性・回帰テスト"]
    end

    Lib --> Quantelia
    IR --> Quantelia
    Comp --> Cerune
    Comp --> IR
    Comp --> Lib
    Ver --> IR
    Ver --> Lib
    Ver --> Cerune
    Exp --> Lib
    Exp --> IR
    Exp --> Comp
    Exp --> Ver
    Quantelia --> Cerune
```

| 論理責務（仮称） | 主な担当内容 | この責務に含めないもの |
| --- | --- | --- |
| **Cerune** | 汎用プログラミング言語、Source 側意味論、完成済み HIR（`ir::Program`）、独立実行器（IR / MIR / SSA / VM）、観測 bundle（`cerune observe`）、出自・停止契約 | ML 専用構文、ニューラルネットワーク層、学習アルゴリズム |
| **Quantelia** | ML 非依存の汎用数値計算、`TensorF32` / `TensorF64`、`ShapeCheck`、決定論的線形代数、健全な区間演算・多段ボックス伝播、IEEE 754 誤差階層 | Nerune への依存、ニューラルネットワーク、Autograd、Optimizer、計測ベンチマーク（Whitebase 領域） |
| **Nerune Library** | 共通モデル表現、ニューラルネットワーク層定義、推論（`forward`）、活性化関数、Autograd、損失関数、Optimizer、学習ループ（凍結レーン訓練を含む） | 言語コンパイラ変換、Source コード復元 |
| **Nerune Model Semantic IR** | モデルの計算意味表現（正規化平面・束・鋭さ $\gamma$・領域表・7 状態 / $\varepsilon$-準 Dead 分類）、IR 独立評価器、汎用意味編集操作、出自・保証定義域・誤差上界・不確実性メタデータ | 学習ループ、Cerune 構文解析、重みへの直接書き戻し最適化ソルバ本体 |
| **Nerune Compiler** | Cerune HIR と Model Semantic IR の接続、モデルからの意味抽出（Model → IR）、Source 復元（IR → Source）、新規 NN へのコード生成（HIR/IR → NN）、既存モデルへの部分コンパイル（直接パッチ・Dead 割当て・深層 Dead 鎖・制約付き書き戻し） | 汎用言語としての Cerune コンパイラ実装の複製 |
| **Nerune Verification** | 意味保存検査、編集契約、事前固定 $(E, I, B)$ 反証テスト、OOD 外挿・目覚め監査、事前競合警告、Cerune 複数実行経路の独立実行比較、負例棄却 | 研究仮説の探索そのもの、ベンチマーク専用の性能最適化 |
| **Nerune Experiments** | Phase 1〜5c 等の研究実験、凍結観測 JSON、失敗分類、対照実験、再現手順、回帰テスト、人間向け解説文書 | 公開ライブラリとしての API 固定（実験 API を無条件に公開契約へ昇格しない） |

### 混同してはならない 2 つの実行・変換概念

本設計では、次の 2 つを厳密に区別します。

1. **Cerune で記述されたモデル解析・編集プログラムを既存の Cerune 実行経路で動かすこと（実装済み）**：
   - 例：`examples/model_semantic_ir_v2.ceru` を `cerune run` / `run-mir` / `run-mir --ssa` / `run-vm` で実行すること。
   - これは「Cerune をホスト言語として書かれた解析・編集ライブラリを Cerune 実行器で実行している」状態であり、モデル構造をデータとして操作しているにすぎません。
2. **Cerune HIR からニューラルネットワークそのものを生成すること（最小試作済み・段階的拡張中：Nerune Compiler 責務）**：
   - 例：Cerune で書かれた純粋関数（区分線形規則等）を `ir::Program`（HIR）として受け取り、Model Semantic IR（NEIR）を経由して等価なニューラルネットワーク重み（または既存モデルへの部分パッチ）を合成すること。
   - 両者はまったく異なる段階の仕組みであり、前者の完了をもって後者が全面実装済みとみなすことはしません（現在は 1 層および 2 層入れ子 ReLU・滑らか活性化誤差上界付きまで最小実証済み）。

---

## 3. 共通モデル表現による Library と Compiler の接続

「機械学習ライブラリで学習したモデル」と「コンパイラが抽出・編集・新規生成するモデル」が別々のデータ形式へ分裂すると、学習後に IR で編集したり、IR で予約レーンを仕込んだモデルをライブラリで再学習したりする双方向性が失われます。

そのため、両者は **Nerune Library が定義する共通モデル表現（Shared Model Contract）** を共有する構成を目指します。

```mermaid
flowchart LR
    Data["訓練データ・損失・Optimizer"] --> Train["Nerune Library<br/>学習・推論"]
    Train <--> Model["共通モデル表現<br/>(層構造・重み/バイアス・活性化・凍結マスク・出自メタ)"]
    Model --> Extract["Nerune Compiler<br/>意味抽出 (Model → IR)"]
    Extract --> SemIR["Model Semantic IR<br/>(正規化束・状態・定義域・誤差上界)"]
    SemIR --> Edit["意味編集 / HIR 接続<br/>(GenericEditOp / 将来のHIR変換)"]
    Edit --> Patch["Nerune Compiler<br/>部分コンパイル / NN生成 (IR → Model)"]
    Patch --> Model
    SemIR --> Ver["Nerune Verification<br/>事前固定 (E,I,B) & 独立実行比較"]
    Model --> Ver
```

共通モデル表現が持つべき最小要素は次のとおりです（Phase 1〜5c の実測から導出）。

1. **計算グラフ／層記述**：層幅、重み・バイアス配列（`f64` / `f32`）、活性化種別（`ReLU` / `Softplus(β)` / `GELU` / `SiLU`）。
2. **編集・学習の協調メタデータ（任意）**：学習時凍結マスク（Editable IR Lane のように学習中 0 固定する予約ユニット位置）、直前の編集出自・適用済みパッチ履歴。
3. **非破壊変換契約**：抽出・編集・書き戻しは元モデルを破壊せず新しいモデル値を返すことで、検証失敗時の安全な拒否・ロールバックを保証する。

---

## 4. 既存 Nerune 実装の責務マッピング

現在 Nerune リポジトリに実装済みのファイル（`src/tensor.ceru`、`src/semantic_ir.ceru`、`examples/model_semantic_ir_v2.ceru`、`experiments/model_semantic_ir/`、`scripts/verify_ci.py`）が、7 つの論理責務のどれに対応するかを整理します。

| 既存ファイル・主要シンボル | 現在の実装内容 | 対応する論理責務 | 状態・今後の位置づけ |
| --- | --- | --- | --- |
| `src/tensor.ceru`: `TensorF32`, `from_data`, `rank`, `numel` | 初期 `f32` Tensor 表現 | **Quantelia**（本来責務） | `Quantelia/src/tensor_f32.ceru` と重複。当面は互換維持のため残し、依存参照手段が整い次第 Quantelia へ統一。 |
| `src/semantic_ir.ceru`（L15–91）: `abs_f64`, `max_f64`, `min_f64`, `sqrt_f64`, `row_l1_norm`, `row_l2_norm`, `row_dot` | `f64` 汎用数値演算・行ノルム・内積 | **Quantelia**（本来責務） | `Quantelia/src/linalg.ceru` と重複。Cerune の単体実行性を保つため一時同居、将来 Quantelia へ委譲。 |
| `src/semantic_ir.ceru`（L107–125）: `ErrorTier`, `classify_error_tier` | IEEE 754 誤差 4 階層分類 | **Quantelia**（型・判定）＋ **Nerune Verification**（利用） | `Quantelia/src/error_tier.ceru` と重複。将来 Quantelia 側を正本とする。 |
| `src/semantic_ir.ceru`（L36–41, 127–145）: `relu_f64`, `ReLUMLP`, `forward_one` | ReLU 活性化・1 隠れ層モデル表現・単一サンプル推論 | **Nerune Library** | 共通モデル表現の最小原型。ML 固有のため Quantelia へは移さない。 |
| `src/semantic_ir.ceru`（L97–105, 147–503）: `UnitState`, `SemanticIRv2`, `apply_symmetry_transform`, `classify_unit_on_domain`, `extract_semantic_ir_v2`, `evaluate_ir_one`, `canonical_ir_max_diff`, `GenericEditOp`, `evaluate_edited_ir_one`, `edit_boundary_distance` | 7 状態分類・対称性変換・IR 抽出・独立評価・汎用編集操作・事前予測 | **Nerune Model Semantic IR**（うち `extract_semantic_ir_v2` は **Compiler [Model→IR]** の入口、$\ell_1$ 区間計算は将来 **Quantelia `interval.ceru`** へ委譲） | 現行の Cerune IR v2 中核実装。抽出（変換）と IR データ・評価を論理的に区別する。 |
| `src/semantic_ir.ceru`（L505–580）: `apply_direct_plane_patch`, `DeadAllocResult`, `apply_math_dead_alloc` | 平面直接パッチ、認証済み `MathematicallyDead` 割当て | **Nerune Compiler**（既存モデルへの部分書き戻し） | 新規 HIR→NN 生成とは区別し、「既存モデルへの部分コンパイル」責務に分類。 |
| `src/semantic_ir.ceru`（L582–662）: `EIBReport`, `evaluate_frozen_eib` | 事前固定 $(E, I, B)$ 反証評価・合否判定 | **Nerune Verification** | 空 $E$/$I$ 拒否を含む反証契約の Cerune 実装。 |
| `examples/model_semantic_ir_v2.ceru`（`T1`〜`T6`） | 7 状態・対称性・ID/OOD 編集・Dead 割当て・OOD 目覚め・負例棄却の 6 検証 | **Nerune Verification** ＋ **Nerune Experiments** | Cerune 4 経路で実行するクロス言語検証スイート。 |
| `scripts/verify_ci.py`, `.github/workflows/ci.yml` | Python 29 テスト・チュートリアル・Docs リンク・Cerune 4 経路バイト一致検証 | **Nerune Verification** | 自動回帰・独立実行比較の CI 基盤。 |
| `experiments/model_semantic_ir/*.py`, `observations_*.json`, `docs/guide/*` | Phase 1〜5c 実験・監査対照実験・未丸め観測 JSON・人間向けガイド | **Nerune Experiments** | 研究記録として凍結・蓄積。検証済み契約のみを段階的に Cerune 側へ還元。 |

---

## 5. Cerune 本体の既存基盤の調査と再利用方針

Cerune 本体の `examples/ir_stages`、観測 bundle（`docs/design/observation-bundle.ja.md`）、独立実行器（`docs/design/ir-executor.ja.md` / `mir-executor.ja.md`）、および Rust クレート公開モジュール（`src/lib.rs`）を調査した結果、次の 4 点を新しい実験・検証・コンパイラ基盤へ再利用できます。

| Cerune 本体の既存機能 | 実装の現状（調査確認済み） | Nerune での再利用方針と注意点 |
| --- | --- | --- |
| **完成済み HIR（`cerune_lang::ir::Program`）** | `src/lib.rs` で `pub mod ir; pub mod modules;` を公開。型・名前・generic・enum/match・所有展開済みの HIR を `modules::load(path)?.to_ir()` で取得可能。一方、`emit-ir`（`.ceir`）のテキスト読み込み loader は未実装。 | 将来の **Nerune Compiler（HIR → Model Semantic IR）** 試作では、独自パーサや `.ceir` テキスト解析を避け、Cerune の Rust API が返す完成済み `ir::Program` を直接入力にする（意味論の二重定義を防止）。 |
| **4 種の独立実行器（`run` / `run-mir` / `run-mir --ssa` / `run-vm`）と `runtime-v1`** | `ir_executor`・`mir_executor`・`ssa_executor`・`vm` が共通フロントエンドの HIR から独立に実行され、出力バイト列・停止コード・`NodeId`/`Span`・メモリ予算を比較可能（`examples/ir_stages/*`）。 | ①現行の **Nerune Verification**（`scripts/verify_ci.py`）で Cerune 実装例の 4 経路一致検証に既に利用中。②将来の双方向コンパイラ検証では、「元 Cerune 関数の `ir_executor` 実行結果」と「コンパイル生成した NN モデルの推論出力」を照合する基準オラクルとして再利用できる。 |
| **観測 bundle（`cerune observe`）** | 1 回の frontend 処理から `manifest.json`・`sources.json`・`program.ceir`・`program.mir.txt`・`program.ssa*.txt`・`program.lir.txt`・`program.origins.s` を、新規ディレクトリ限定・非上書き・未実行（`executed: false`）・日時非依存・変換列と入力索引付きで保存（`cerune-observation-v1/v3/v4`）。 | ①Nerune の Cerune 実装例そのものの変換過程記録に利用可能。②**Nerune 独自のモデル編集・観測バンドル**（抽出 IR・編集操作・書き戻し前後モデル・$(E, I, B)$ 検証結果）を設計する際、Cerune の「非上書き・`manifest.json` 索引・版付き変換列・観測と実行の分離」契約を設計テンプレートとしてそのまま踏襲する。 |
| **動的配列の所有とメモリ予算（`examples/ir_stages/owned_values.ceru`, `--array-heap-limit`）** | 動的配列の独立値コピーと明示的なヒープ予算超過診断（`allocation-limit-exceeded`）を 4 経路で一致検証可能。 | `src/semantic_ir.ceru` で確認した配列コピーコスト知見と合わせ、Nerune のテンソル／モデル操作が過大な暗黙コピーを起こしていないかを `--array-heap-limit` 付きの検証ケースで確認できる。 |

---

## 6. Nerune と Quantelia 間の重複機能と段階的分離方針

現在、Nerune と Quantelia の間で次の 3 領域に数値計算機能の重複が存在します。

1. `Nerune/src/tensor.ceru`（`TensorF32`） ⇄ `Quantelia/src/tensor_f32.ceru`
2. `Nerune/src/semantic_ir.ceru` 上部の `abs_f64`, `max_f64`, `min_f64`, `sqrt_f64`, `row_l1_norm`, `row_l2_norm`, `row_dot` ⇄ `Quantelia/src/linalg.ceru`
3. `Nerune/src/semantic_ir.ceru` の `ErrorTier`, `classify_error_tier` および $\ell_1$ 区間計算 ⇄ `Quantelia/src/error_tier.ceru`, `Quantelia/src/interval.ceru`

### 段階的な共有・分離方針（大規模リファクタリングを先行条件にしない）

Quantelia の設計文書（`docs/design/architecture.ja.md`）にも記載されているとおり、現行 Cerune の `import` は相対パスの `.ceru` ファイル解決であり、パッケージマネージャは先行導入しません。したがって次の 3 段階で安全に移行します。

- **段階 1（完了・重複の明示管理）**：Nerune 単体クローンで CI が通る状態を保ちつつ、新規の汎用数値プリミティブ（例：行列積、初等関数、一般ボックス区間伝播）は **最初から Quantelia にのみ追加** し、Nerune 側での新規重複を増やさない。
- **段階 2（実施中・固定コミット参照による接続）**：Quantelia を固定コミット（`24316ac`）で `vendor/quantelia/` に同期し、`scripts/sync_quantelia.py --check` によるハッシュ検証 CI で `Nerune → Quantelia → Cerune` の単方向依存を再現可能にした。新規の `src/nn/*`, `src/train/*`, `src/autograd/*` はすべて `vendor/quantelia/` を `import` している。
- **段階 3（予定・レガシー重複除去と CPS 移行）**：Cerune のパッケージシステム（CPS）導入後に `vendor/quantelia/` を撤去し、レガシーの `src/tensor.ceru` および `src/semantic_ir.ceru` 内の残存重複も Quantelia からの `import` へ統一する。

---

## 7. 独立した 2 系統のロードマップ

「通常の機械学習ライブラリ（Track A）」と「Model Semantic IR・双方向コンパイラ（Track B）」は、**共通モデル表現の契約だけを意識しつつ、互いにブロックせず独立して進められるロードマップ**とします。

### Track A：Nerune Library（通常の機械学習ライブラリ開発）

| 段階 | 目標と主な実装項目 | 完了確認の目安 |
| --- | --- | --- |
| **L1. Quantelia 接続と基本 Tensor 演算（段階 1・3 完了）** | Quantelia（`24316ac`：`linalg` へ `vec_*` / `matvec_transpose_f64` / `outer_accum_f64` / `matmul_f64` に加え純粋決定論的 `exp_f64` / `ln_f64` / `sigmoid_f64` / `tanh_f64` / `log1p_exp_f64` を追加）を暫定 `vendor/quantelia/`＋ハッシュ検証 CI 経由で接続（CPS 導入後の撤去手順は [vendor/quantelia/README.md](../../vendor/quantelia/README.md) に明記） | `scripts/sync_quantelia.py --check` および Quantelia/Nerune 4 経路一致を確認済み |
| **L2. ニューラルネットワーク層と推論（共通モデル表現）（段階 1・3 完了）** | `src/nn/{activation,dense,mlp}.ceru` を実装（`Identity` / `ReLU` / `Softplus` / `SiLU` / `GELU` と厳密導関数、`DenseLayer`・`freeze_mask`・多層 `MLPModel`・型付き検証 `LayerCheck`/`ModelCheck`・単層／多層逆伝播）。[examples/mlp_inference.ceru](../../examples/mlp_inference.ceru) / [examples/deep_and_smooth_mlp.ceru](../../examples/deep_and_smooth_mlp.ceru) および `bidirectional_compiler` で 4 経路照合を実証 | 滑らか活性化 3 種の有限差分照合（$\le 10^{-7}$）、単層・2 層入れ子・3 隠れ層モデルの実 Nerune Library 4 経路一致（$\le 10^{-12}$）を確認済み |
| **L3. 決定論的 Autograd（段階 2・4 完了）** | レイヤー単位の明示的 Forward/Cache/Backward（`dense_backward`・多層 `mlp_backward`・`freeze_mask` 厳密ゼロ化）に加え、値ベースの汎用計算グラフ Tape AD（[src/autograd/tape.ceru](../../src/autograd/tape.ceru)：共有部分式・ダイヤ型 DAG・全 15 演算）を実装済み | 単層・多層・ダイヤ型 DAG とも中心有限差分と $\le 10^{-7}$〜$10^{-8}$・凍結ユニット厳密 0 を Cerune 4 経路で確認済み |
| **L4. 損失関数・Optimizer・学習ループ（段階 2・4 完了）** | `src/train/{rng,loss,optim}.ceru`（Cerune #342 整合の明示状態 PRNG `RngState`、MSE、数値安定 Softmax・Cross-Entropy・BCE、`freeze_mask` 厳密保持 SGD / Adam）を実装。[examples/mlp_train.ceru](../../examples/mlp_train.ceru) / [examples/deep_and_smooth_mlp.ceru](../../examples/deep_and_smooth_mlp.ceru) / [examples/tape_and_classification.ceru](../../examples/tape_and_classification.ceru) で 4 経路実証 | 単層・3 隠れ層予約 Dead 鎖回帰、3 クラス分類（精度 100%）、`GELU` ネイティブ学習→鋭さダイヤル $\gamma$ 誤差上界付き部分コンパイル→4 経路再推論まで確認済み |
| **L5. モデル入出力（シリアライズ）** | 共通モデル表現（重み・構造・活性化・メタデータ）の決定論的保存・読込形式 | Python 学習済みモデル ⇄ Cerune 推論・IR 抽出の往復確認 |

### Track B：Model Semantic IR・Compiler・Verification（双方向コンパイラ研究・実装）

| 段階 | 目標と主な実装項目 | 完了確認の目安 |
| --- | --- | --- |
| **C1. 基礎検証と契約確立（完了済み）** | Python Phase 1〜5c（29 自動テスト・監査対照実験・人間向けガイド 10 本）、Cerune IR v2 最小再現、Quantelia 区間・誤差階層切り出し、両リポジトリ CI | 全テスト・チュートリアル・両リポジトリ CI が通過済み |
| **C2. IR v2 契約の拡充と観測バンドル設計** | Cerune 側 IR v2 への束統合（`PlaneBundle`）・多出力対応・Quantelia `interval.ceru` 連携、Cerune `observe` に倣った非上書きモデル編集観測バンドル形式の設計 | 抽出→編集→$(E, I, B)$ 検証のバンドル出力と 4 経路一致 |
| **C3. 方向 B 試作（Cerune HIR → Model Semantic IR → NN 重み生成）（最小実装・検証済み）** | Cerune Rust API（`ir::Program`）から「純粋 1 層 CPWL サブセット」を受け取り、Model Semantic IR 経由で新規 ReLU MLP 重みを解析的に生成（未対応構文・容量不足は 7 分類＋`NodeId`/`Span` で明示拒否）。実装・観測バンドル: [experiments/bidirectional_compiler/README.md](../../experiments/bidirectional_compiler/README.md) | 元 Cerune 関数の実 `ir_executor` 実行結果・独立 IR・生成 NN 出力が ID/OOD で機械精度一致（$\le 4.44\times 10^{-16}$）を確認済み |
| **C4. 方向 A 試作（Model Semantic IR → Cerune Source 復元）（最小実装・検証済み）** | 抽出済み IR（大域アフィン＋正規化平面／束＋保証定義域・保証水準・出自コメント）から人間可読な Cerune 関数ソースを生成（未検証の意味ラベル捏造なし）。Python 学習済みモデル 2 本でも検証済み | 復元 Cerune ソースを実 `cerune_lang::compile_to_ir`＋`ir_executor::run` で実行し、元モデル出力と `4.44e-16` で一致を確認済み |
| **C5. 既存モデルへの部分コンパイルと拡張・実データ検証（最小試作済み・拡張中）** | 1 層 ReLU MLP での `DirectBundlePatch` / `CertifiedDeadAlloc` 部分コンパイル・事前固定 $(E, I, B)$ 検証・空 $E$ 拒否・曲線モデル拒否は [experiments/bidirectional_compiler/README.md](../../experiments/bidirectional_compiler/README.md) で最小実証済み。今後は多層（$L \ge 2$）HIR lowering、滑らかな活性化関数、実世界データ、損失 vs 教師情報量分離、および Cerune `experiments/lean` / `experiments/k` に着想を得た有界形式的翻訳検証との接続を進める | 事前固定 $(E, I, B)$ ＆ OOD 反証、事前競合警告 FN=0、適用不能時の安全な拒否を多層・実データへ拡張確認 |
