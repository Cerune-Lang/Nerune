# Nerune 双方向コンパイラ科学研究サイクル・ロードマップ（M1–M5）

[ドキュメント案内](../README.md) | [研究範囲と実測まとめ](../research-overview.ja.md) | [統合技術記事（日本語）](../articles/semantic-ir-simplification-and-scientific-cycle.ja.md) | [English](../articles/semantic-ir-simplification-and-scientific-cycle.en.md)

---

## 1. 研究の位置づけ：モデル規模拡大ではなく双方向コンパイラ固有の科学サイクルへ

本ロードマップは、LLM の規模拡大や CEGIS の試行回数増加に頼るのではなく、**Cerune HIR ⇄ Semantic IR（S2/S1/S0）⇄ ニューラルネットワーク重み**を双方向に結ぶ Nerune だからこそ実現できる科学研究サイクルを段階的に実装・検証するための設計書です。

```text
観測（実測の破綻・冗長膨張・反例）
  ↓
意味抽出（Semantic IR・識別可能性監査・因果抽象 S2）
  ↓
共通性の発見（反例 5 ファミリー分類 F1–F5）
  ↓
理論化（Lean 4 定理 T101–T106 ＆ 予測反例 CE23–CE26）
  ↓
未知の現象の予測（CE23–CE26・ゼロオフセット固定トレードオフ・CE24 BOS 誤発火）
  ↓
検証（Rust SISM・実 LLM 120 試行アブレーション・異種モデル間 S2 移植・Paletta 6 経路暗号検証）
```

出発点となった象徴的な観測は、先行研究（PR #11）で `qwen2.5-coder:14b` が本来定数 `0.0` を返せばよい `T5_interior_bump_ce22_trap` に対し **141 パラメータ・深さ 2** まで回路を膨張させた事例です。本研究はこれを単なる「LLM の推論失敗」として処理せず、**計算構造の意味抽出・等価変換・最適化および反例予測の体系**として解剖しました。

---

## 2. マイルストーン一覧と到達状況（M1–M5）

| マイルストーン | 目的・研究課題 | 主要成果物 | 状態・検証結果 |
| --- | --- | --- | --- |
| **M1** | Semantic IR 厳密等価単純化と連続領域認証 | [`src/ir_simplify.rs`](../../experiments/bidirectional_compiler/src/ir_simplify.rs), `nerune-neir simplify`, [`SemanticSimplify.lean`](../../experiments/formal_verification/NeruneVerify/SemanticSimplify.lean) (`T101`–`T106`), [`ir_simplify_and_ce_tests.rs`](../../experiments/bidirectional_compiler/tests/ir_simplify_and_ce_tests.rs) | **完了・マージ済み（PR #12 / `0a42049`）**<br>実測 14B `T5` を **`141 → 22` パラメータ（`6.41×`）**・深さ `2 → 1`・相殺キンク `4` 本除去・隠れ対称性欠損 **`97 → 0`** へ縮約し、1-box SISM 上界を **`3.97 → 2.61`（`34.3%` タイト化）**。Telgarsky のこぎり波は深さ縮約を正直拒否、対角 2D は予算超過時にフェイルクローズド差し戻し。 |
| **M2** | 反例 5 ファミリー統合分類と未知反例 `CE23`–`CE26` の予測・検証 | [`counterexample_taxonomy.json`](../../experiments/formal_verification/counterexample_taxonomy.json), [`test_counterexample_taxonomy.py`](../../experiments/model_semantic_ir/test_counterexample_taxonomy.py), `SemanticSimplify.lean` (`CE23`–`CE26`) | **完了・マージ済み（PR #12 / `0a42049`）**<br>全 26 反例（`CE1`–`CE26`）を 5 構造ファミリー（`F1`–`F5`）へ一意分類。Lean 4 **136/136 宣言**（110 定理・26 反例、`sorryAx`・独自公理ゼロ）。予測反例 `CE25`（弾性深さエイリアシング `r=1..4` 一致 vs `r=5` 差 `16`・`r=6` 差 `112`）を Rust で実証。 |
| **M3** | IR ガイド＆観測反例限定ソルバ分離 Verified-iWSP 4 アーム比較＋iWSP 共通課題（`T1`–`T10`） | [`run_verified_iwsp_m3_ablation.py`](../../experiments/model_semantic_ir/run_verified_iwsp_m3_ablation.py), [`observations_m3_iwsp_ablation_local.json`](../../experiments/model_semantic_ir/observations_m3_iwsp_ablation_local.json), [`observations_m3_iwsp_ablation_colab_14b.json`](../../experiments/model_semantic_ir/observations_m3_iwsp_ablation_colab_14b.json) | **完了・マージ済み（PR #13 / `a376cb6`）**<br>3 スケール（4B/7B RTX 3070 + 14B Colab T4）計 **120 試行**完了。14B `T5` で `arm2`（141p 失敗）→ `arm3`（IR 単純化のみ、最大 9p・2 ターン合格）の因果抑止を確認。`arm4` で合計 **`24/30`（`80.0%`、偽合格 `0/24`）** 到達（4B `6/10`・7B `9/10`・14B `9/10`）。同時に `T9` のゼロオフセット除去による節点固定トレードオフを発見。 |
| **M4** | 異種モデル間 S2 意味移植（GPT-2 ⇄ Qwen2.5 ⇄ SmolLM2）＆ `CE24` 実モデル検証 | [`run_m4_cross_model_s2_transfer.py`](../../experiments/model_semantic_ir/run_m4_cross_model_s2_transfer.py), [`observations_m4_cross_model_s2_transfer.json`](../../experiments/model_semantic_ir/observations_m4_cross_model_s2_transfer.json), [`test_m4_cross_model_s2_transfer.py`](../../experiments/model_semantic_ir/test_m4_cross_model_s2_transfer.py) | **完了（PR #14）**<br>ブラインド抽出したモデル非依存 S2 契約（Python + Pure Rust `nerune-neir verify-s2` 両合格）を異種アーキテクチャへ移植。`SmolLM2-135M` 実 BOS ノルムスパイク（`3.03×`）でナイーブ S1 加算ゲートが `OOD ΔPPL +43,773` 崩壊する `CE24` を実証し、無バイアス斉次 SwiGLU（`T95`）で `ΔPPL ≈ 0` と `3×` 負裾収縮を確認。併せてソース抽出ノイズ伝播および H8 開語彙拒否境界を記録。 |
| **M5** | Paletta 6 経路暗号検証拡張・Luve 互換読み取り専用証拠仕様・日英技術記事 | [`examples/paletta/simplify_ce/`](../../examples/paletta/simplify_ce/program.ceru), [`evidence_summary.json`](../../examples/paletta/evidence_summary.json), [`nerune-paletta-luve-evidence.ja.md`](nerune-paletta-luve-evidence.ja.md), 日英統合技術記事 | **完了（PR #14）**<br>未改変 Paletta による 2 ケース・各 6 経路（`hir/mir/ssa/vm/saved-ir/saved-vm`）`verify`＆`replay` 全合格（`agreement=true, passed=true`）、Luve 互換固定要約バンドル監査、および全 5 マイルストーンの日英技術記事化。 |

---

## 3. 反例 5 ファミリー統合分類（`counterexample_taxonomy.json`）

| Family ID | 名称 | 共通の数学的構造 | 収録反例（全 26 件） |
| --- | --- | --- | --- |
| `F1_domain_and_discretization` | 定義域外・離散化ギャップ | 有限標本や局所定義域 $D$ での一致が連続内点や OOD へ一般化しない | `CE1`, `CE6`, `CE17`, `CE22` |
| `F2_floating_point_and_smooth_mismatch` | 浮動小数点丸め・滑らか活性化仮定破綻 | IEEE-754 丸め吸収や ReLU `[0, 1]` 勾配仮定の非単調活性化への誤適用 | `CE3`, `CE20` |
| `F3_cross_coordinate_and_norm_coupling` | 座標間・正規化・ノルムスパイク結合 | LayerNorm/RMSNorm の動径・共通モード結合、加算バイアス崩壊、外れ値次元 | `CE2`, `CE4`, `CE5`, `CE7`, `CE8`, `CE9`, `CE10`, `CE11`, `CE12`, `CE13`, **`CE24`** |
| `F4_dynamical_and_recurrent_instability` | 力学系・反復展開の不安定性 | 非縮小写像（$L_{\text{step}} \ge 1$）の発散、固定展開深さ過適合、GDA/DDIM 誤差増幅 | `CE14`, `CE15`, `CE16`, `CE21`, **`CE25`** |
| `F5_non_identifiability_and_redundancy` | 非識別可能性・隠れ対称性・冗長膨張 | 深さ $L \ge 2$ の置換・正スケーリング以外の隠れ対称性、相殺キンク、OOD 零空間漏洩 | `CE18`, `CE19`, **`CE23`**, **`CE26`** |

---

## 4. 未解決の証明義務と正直な適用限界

本ロードマップ完了時点でも、以下は **未解決（OPEN）** として明確に区別し、過大主張しません。

- `OPEN-1`: 実 `cerune-lang` HIR 操作的意味論と Lean 4 モデル間のエンドツーエンド結合。
- `OPEN-2`: 超越関数（`exp`/`tanh`/`erf`）の実数解析的厳密誤差証明。
- `OPEN-3`: `FloatLib Binary 11 52` による Quantelia IEEE-754 `f64` ビット厳密丸め証明。
- `OPEN-4`: Cerune 4 実行経路（IR/MIR/SSA/VM）の普遍等価性（現在は有限証人ケースの 6 経路暗号照合）。
- `OPEN-5`: 一般の多層 $L \ge 2$ トロピカル多面体に対する決定可能な標準形逆抽出（`CE18` で非一意性を証明済み；M1 単純化器は深さ 2 の可約サブクラスを厳密縮約し、Telgarsky 等の不可約深層回路は正直に拒否する）。
- `OPEN-6`: ホスト言語の UTF-8 精錬・一般オープン語彙エンティティの低ランク転移（H8 で明示拒否を維持）。
- **新規に観測した手法境界（M3・M4）**:
  1. **正規化と編集自由度のトレードオフ（M3 `T9`）**: ゼロオフセット除去（`relu(x0 - 0.0) → relu(x0)`）は評価・検証用には最小だが、節点最適化前の編集テンプレートへ適用すると節点が `0.0` に固定される。
  2. **ソース抽出純度の伝播と小規模ターゲット容量（M4）**: S2 移植品質はソース側のブラインド抽出純度（`Qwen2.5` `1.000` vs `GPT-2` `0.825`）とターゲット側の自然表現容量（`GPT-2`/`Qwen2.5` vs `SmolLM2-135M`）に依存する。
