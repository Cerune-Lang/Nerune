# 双方向コンパイラ上の科学研究サイクル：Semantic IR 等価単純化・反例 5 ファミリー予測・ツール分離 CEGIS（120 試行）・異種モデル間 S2 移植・Paletta 6 経路検証

[English](semantic-ir-simplification-and-scientific-cycle.en.md) | [研究ロードマップ（M1–M5）](../specs/bidirectional-compiler-research-roadmap.ja.md) | [ドキュメント案内](../README.md) | [先行記事：Verified-iWSP 実 LLM 98 試行](verified-iwsp-real-llm-cegis.ja.md)

---

## 要旨（Executive Summary）

先行実験（PR #11）で `qwen2.5-coder:14b` を Verified-iWSP CEGIS ループへ接続した際、本来 `return 0.0;` で済む 1 次元課題（`T5_interior_bump_ce22_trap`）に対し、モデルが **141 パラメータ・深さ 2** の複雑な入れ子 ReLU 回路を積み上げて未解決に終わる現象を観測した。本稿は、この事例を単なる「LLM の推論失敗」として片付けるのではなく、**双方向コンパイラ（Cerune HIR ⇄ Semantic IR ⇄ ニューラルネットワーク重み）だからこそ成立する科学研究サイクル**——

$$\text{観測} \longrightarrow \text{意味抽出} \longrightarrow \text{共通性の発見} \longrightarrow \text{理論化} \longrightarrow \text{未知の現象の予測} \longrightarrow \text{検証}$$

——として 5 段階（M1–M5）にわたり実装・形式化・実測した統合記録である。主な結果は以下の通り。

1. **M1（Semantic IR 厳密等価単純化器 `ir_simplify.rs` / `nerune-neir simplify` + Lean 4 `T101`–`T106`）**:
   - 実測 14B `T5` 回路を連続領域 SISM `DifferentialZonotope` 認証付きで **`141 → 22` パラメータ（`6.41×` 圧縮）**・深さ **`2 → 1`**・相殺キンク **`4` 本除去**・隠れ対称性欠損 **`97 → 0`** へ厳密縮約し、ゼロ仕様に対する 1-box SISM 差分上界を **`3.969 → 2.609`（`34.3%` タイト化）**した。
   - 一方で不可約な深さ 2 回路（Telgarsky のこぎり波）は深さ縮約を正直に拒否し、対角 2D キンクで BnB 予算が尽きた場合はフェイルクローズドで元回路へ安全に差し戻す。
2. **M2（反例 5 ファミリー分類 `counterexample_taxonomy.json` + 予測反例 `CE23`–`CE26`）**:
   - 既存 22 件と新規予測 4 件の全 **26 反例**を 5 つの数学的構造ファミリー（`F1`–`F5`）へ一意分類し、Lean 4 カーネル（`v4.36.0`）で **136/136 宣言**（110 定理・26 反例、`sorryAx`・独自公理ゼロ）を機械確認した。予測反例 `CE25`（弾性深さエイリアシング：`r=1..4` 厳密一致 vs `r=5` 差 `16.0`・`r=6` 差 `112.0`）を Rust で実証した。
3. **M3（IR ガイド＆観測反例限定ソルバ分離 Verified-iWSP 4 アーム比較・全 120 実測試行）**:
   - `T1`–`T7` に iWSP（`arXiv:2611.18114`）着想の共通プリミティブ 3 題（`T8` 2D `max2`・`T9` 2D 重み付き $\ell_1$・`T10` Banach 縮小 4 段ループフィルタ $L_{\text{step}}=0.5$）を加えた 10 課題で、`gemma3:4b`・`qwen2.5-coder:7b`（ローカル RTX 3070, 80 試行）および `qwen2.5-coder:14b`（Colab T4, 40 試行）の 4 アーム制御比較を実施した。
   - **因果的 `CE26` 抑止**: 14B `T5` は `arm2`（SISM のみ）で再び **141 パラメータに膨張して失敗**したのに対し、`nerune-neir simplify` のみを追加した `arm3`（オーバーヘッド `0.107s`）では **最大 9 パラメータ・2 ターンで厳密 `0.0` に解決**した。
   - **責務分離 `arm4`（LLM＝離散構造、純 NumPy ソルバ＝観測済み反例点のみからの係数適合、Nerune＝単純化＋連続 SISM 認証）**: 隠し仕様 `spec_source` へのオラクル参照ゼロのまま、連続認証合格率が 3 スケール合計で **`5/30 (16.7%) → 24/30 (80.0%)`**（4B `6/10`・7B `9/10`・14B `9/10`）、偽合格率 **`0/24 (0.0%)`**（有限格子 `arm1` は **`3/4 = 75.0%`** 偽合格）へ向上し、14B の LLM 計算時間も **`465.0s → 159.6s`（`2.91×` 短縮）**した。
   - **発見した正直な失敗境界（`T9`）**: 4B/7B/14B 全スケールで `T9` が未解決となった原因を解剖し、正規化パスのゼロオフセット除去（`relu(x0 - 0.0) → relu(x0)`）が編集テンプレート上の節点移動自由度を凍結するトレードオフを特定した。
4. **M4（異種アーキテクチャ間 S2 意味移植＆`CE24` 実モデル検証）**:
   - `Qwen2.5-0.5B`（RMSNorm + SwiGLU）からラベルゼロでブラインド抽出したモデル非依存 S2 契約（Python + Pure Rust `nerune-neir verify-s2` 両合格、抽出純度 `1.000`）を `GPT-2 Small`（LayerNorm + GELU）へ移植し、未見第 6 テンプレート対比較 **`100% (8/8)`**・Top-1 **`75% (6/8)`**・不変集合 $I$ 逆転 **`0/6`**（L1 差 **`0.0`**）・未見散文 **`ΔPPL = 0.000000`**・可逆アンリンク **`0.0`** を達成した。
   - 予測反例 `CE24` の対照実験として、実 BOS ノルムスパイク **`3.03×`** を持つ `SmolLM2-135M` 上でナイーブ S1 加算ゲートが未見散文 **`ΔPPL = +43,772.95`**（`+38,500.23`）へ崩壊するのに対し、S2 適応・無バイアス斉次 SwiGLU（定理 `T95`）が **`ΔPPL = -0.0018`**（`-0.0054`）および `3×` 動径ストレスでの負裾収縮（`0.00144 → 0.0`）を保つことを実証した。同時に、ソース抽出ノイズ伝播（`GPT-2` 純度 `0.825`）・小型ターゲット表現容量限界（`SmolLM2-135M` 未見 `0.50`）・`H8` 開語彙低ランク転移拒否を正直な境界として確定した。
5. **M5（Paletta 6 経路暗号検証拡張・Luve 読み取り専用証拠仕様）**:
   - M1–M2 の主要性質（14B `T5` `141p ≡ 22p`・`T101`–`T103`・`CE23`・`CE24`・`CE25`・Telgarsky 証人）を単一ファイル・`import` ゼロの Cerune 証人 [`examples/paletta/simplify_ce/program.ceru`](../../examples/paletta/simplify_ce/program.ceru) に凝縮し、未改変 Paletta で **全 6 経路（`hir / mir / ssa / vm / saved-ir / saved-vm`）`verify`＆`replay` 合格**（`agreement: true, passed: true`）を取得した。さらに Luve（`luve-evidence`）互換の読み取り専用固定要約バンドル [`examples/paletta/evidence_summary.json`](../../examples/paletta/evidence_summary.json) を整備した。

---

## 1. 動機：14B モデルによる「141 パラメータのゼロ回路」は何を意味するか

PR #11 の Colab T4 実測において、`qwen2.5-coder:14b` は `T5_interior_bump_ce22_trap`（仕様 $f^*(x) = 0$ on $[-1, 1]$、スターター $\operatorname{relu}(0.5 - \operatorname{relu}(x - 0.5) - \operatorname{relu}(0.5 - x))$）に対し、反例が返るたびに局所的な相殺項を継ぎ足し、最終的に以下の深さ 2・**141 パラメータ**（`1 → 10 → 10 → 1`）回路を生成した。

```cerune
fn cand_fn(x0: f64) -> f64 {
    return relu(0.5 - relu(x0 - 0.5)) - relu(0.5 - relu(x0 + 0.5))
         + relu(0.5 - relu(x0)) - relu(0.5 - relu(-x0))
         - relu(0.5 - relu(x0 - 0.25)) + relu(0.5 - relu(x0 + 0.25))
         - relu(0.5 - relu(x0 - 0.75)) + relu(0.5 - relu(x0 + 0.75))
         - relu(0.5 - relu(x0 - 0.125)) + relu(0.5 - relu(x0 + 0.125));
}
```

Nerune の双方向コンパイラと One-Sided Jacobi SVD 識別可能性監査器（`src/identifiability.rs`）でこの回路を解剖すると、次の事実が即座に見える。

- 総パラメータ数は `141`、自明スケーリング自由度 `20` を差し引いた理論最大局所次元は `121` だが、実際の局所機能ヤコビアン階数はわずか **`24`**（隠れ対称性欠損 **`97`**＝局所自由度の **`80.2%`** が冗長）。
- 各項 $\operatorname{relu}(c - \operatorname{relu}(u))$ はクリップ関数 $\min(c, \max(0, c - u))$ であり、実は**深さ 1 に厳密展開可能**である。

つまりこの失敗は「モデルが小さいから起きた」のではなく、**重み空間・ソース空間の局所パッチが冗長な深さ・相殺キンク・隠れ対称性（`CE26`）を蓄積し、検証器（区間抽象解釈）のラッピング誤差まで悪化させる**という構造的現象である。

---

## 2. M1：Semantic IR 厳密等価単純化器と連続領域フェイルクローズド認証

### 2.1 Lean 4 普遍定理（`T101`–`T106`）

[`experiments/formal_verification/NeruneVerify/SemanticSimplify.lean`](../../experiments/formal_verification/NeruneVerify/SemanticSimplify.lean) において、任意の線形順序体 `[LinearOrderedField F]` 上で以下の等価単純化則を機械証明した（`sorryAx`・独自公理ゼロ）。

- **`T101`（クリップ展開）**: $c \ge 0 \implies \operatorname{relu}(c - \operatorname{relu}(u)) = c - \operatorname{relu}(u) + \operatorname{relu}(u - c)$
- **`T102`（正シフト展開）**: $c \ge 0 \implies \operatorname{relu}(c + \operatorname{relu}(u)) = c + \operatorname{relu}(u)$
- **`T103`（ハット展開）**: $c \ge 0 \implies \operatorname{relu}(c - \operatorname{relu}(u) - \operatorname{relu}(-u)) = \operatorname{relu}(u + c) - 2\operatorname{relu}(u) + \operatorname{relu}(u - c)$
- **`T104`（半球反転）**: $\operatorname{relu}(-u) = \operatorname{relu}(u) - u$
- **`T105`（共線束統合＆相殺キンク除去）**: $a\,\operatorname{relu}(u) + b\,\operatorname{relu}(u) = (a+b)\operatorname{relu}(u)$、特に $a+b=0$ でキンクが厳密消滅
- **`T106`（単純化と差分認証の三角不等式）**: $\|f - g\|_\infty \le \varepsilon_1 \land \|g - h\|_\infty \le \varepsilon_2 \implies \|f - h\|_\infty \le \varepsilon_1 + \varepsilon_2$

### 2.2 Rust 4 パス単純化器（`src/ir_simplify.rs` / `nerune-neir simplify`）と実測

[`experiments/bidirectional_compiler/src/ir_simplify.rs`](../../experiments/bidirectional_compiler/src/ir_simplify.rs) は、(1) T8 Dead／常時活性／ゼロ列枝刈り、(2) `T101`–`T103`＋`T86` 冪等則による深さ 2→1 厳密縮約（不可約回路は正直拒否）、(3) 正スケーリング正規化・`T104` 半球反転・`T105` 共線統合＆相殺キンク除去・最小非負残差キャリア合成、(4) **SISM `DifferentialZonotope` + BnB による連続領域フェイルクローズド最終認証**の 4 パスを実行する。

| 対象回路（定義域） | 元パラメータ / 深さ | 単純化後 / 深さ | 隠れ対称性欠損 | 認証状態・特記 |
| --- | --- | --- | --- | --- |
| 実測 14B `T5`（`[-1, 1]`） | `141` / `depth 2` | **`22` (`6.41×`)** / **`depth 1`** | **`97 → 0`** | **認証済** (`max_diff_ub = 4.18e-14`, `17` boxes, 相殺キンク `4` 本除去)。対ゼロ 1-box SISM 上界 **`3.9694 → 2.6094`（`34.3%` タイト化）** |
| `T5` スターターハット（`[-1, 1]`） | `9` / `depth 2` | **`7`** / **`depth 1`** | `1 → 0` | **認証済** (`relu(x0) - 2*relu(x0 - 0.5)`, `max_diff_ub = 1.35e-14`) |
| 厳密ゼロ恒等式（`[-1, 1]`） | `depth 2` | **`2`** / **`depth 0`** | `→ 0` | **認証済** (`return 0.0;`) |
| 軸整列 2D クリップ（`[-1, 1]^2`） | `depth 2` | `depth 1` | 縮減 | **認証済** (`certified = true`) |
| 対角 2D クリップ（低予算 `32` boxes） | `depth 2` | 元へ自動差し戻し | 維持 | **フェイルクローズド差し戻し**（`certified = false, fail_closed_reverted = true`：軸整列 BnB が対角キンクで閉じない場合は安全に元回路を維持） |
| Telgarsky のこぎり波（`[-1, 1]`） | `depth 2` | `depth 2`（縮約拒否） | 維持 | **正直な深さ縮約拒否**（`depth_collapse_applied = false`；表現力上深さ 1 に縮約不能） |

14B `T5` から自動再構築された単純化 Cerune ソースは以下の通り完全に人間可読な深さ 1 形式へ収束した。

```cerune
fn cand_fn(x0: f64) -> f64 {
    h0_0: f64 = relu((-0.625) + x0);
    h0_1: f64 = relu((-0.375) + x0);
    h0_2: f64 = relu((-0.25) + x0);
    h0_3: f64 = relu((-0.125) + x0);
    h0_4: f64 = relu(x0);
    h0_5: f64 = relu((0.125) + x0);
    h0_6: f64 = relu((0.75) + x0);
    return (0.5) + (-h0_0) + h0_1 + (2.0) * h0_2 + h0_3 + (-h0_4) + (-h0_5) + (-h0_6);
}
```

---

## 3. M2：反例 5 ファミリー統合分類と未知反例 `CE23`–`CE26` の予測・検証

既存の 22 反例（`CE1`–`CE22`）を横断分析すると、すべての破綻はわずか **5 つの数学的構造ファミリー**（[`counterexample_taxonomy.json`](../../experiments/formal_verification/counterexample_taxonomy.json)）へ帰着することが分かった。この分類の空白領域から、以下の **4 つの未知反例（`CE23`–`CE26`）を事前に予測**し、Lean 4（全 **136/136 宣言**・公理クリーン）と Rust / 実モデルで検証した。

| 予測反例 | 属するファミリー | 予測した破綻メカニズム | 検証結果 |
| --- | --- | --- | --- |
| **`CE23`** | `F5` 非識別可能性・冗長性 | 相殺されたキンク（$\operatorname{relu}(x-1) - \operatorname{relu}(x-1)=0$）は 0 だが、片側の節点が微小摂動されると大入力で線形発散し、区間検証のラッピングも肥大させる | Lean 4 機械証明＋M1 実測 14B `T5` で相殺キンク 4 本除去による SISM 34.3% タイト化を確認 |
| **`CE24`** | `F3` 座標間・ノルムスパイク結合 | LayerNorm 基準で校正された加算バイアスゲート（`S1` 直接移植）は、通常ノルムで沈黙しても RMSNorm の BOS/sink ノルムスパイク（$s \ge 3$）で誤発火する一方、無バイアス斉次ゲート（`S2` 適応・`T95`）は不変 | Lean 4 機械証明＋M4 実 `SmolLM2-135M`（実スパイク `3.03×`）で加算 `ΔPPL = +43,773` vs 斉次 `-0.0018` を実証 |
| **`CE25`** | `F4` 力学系・反復不安定性 | 非縮小な重み共有ループ（$L_{\text{step}} \ge 2$）は固定展開 $r=1\dots 4$ で厳密一致（差 `0.0`）しても、弾性深さ推論 $r=5,6$ で指数的に破綻する | Lean 4 機械証明＋Rust `ir_simplify_and_ce_tests.rs` で `r=1..4` `VerifiedEquivalent` vs `r=5` 差 `16.0`・`r=6` 差 `112.0` を実証 |
| **`CE26`** | `F5` 非識別可能性・冗長性 | CEGIS の反例駆動局所パッチは、IR 単純化なしでは相殺ユニット・深さ膨張により隠れ対称性欠損を増大させる | Lean 4 機械証明＋M3 実測 14B `T5` で `arm2`（141p 失敗）vs `arm3`（最大 9p 合格）の因果比較で実証 |

---

## 4. M3：IR ガイド＆観測反例限定ソルバ分離 Verified-iWSP（全 120 試行）

### 4.1 実験設計とアンチリーク契約

[`run_verified_iwsp_m3_ablation.py`](../../experiments/model_semantic_ir/run_verified_iwsp_m3_ablation.py) は、既存の `T1`–`T7` に iWSP（`arXiv:2611.18114`）着想の共通アルゴリズム 3 題（`T8` 2D `max(x0, x1) + b`、`T9` 2D 重み付き $\ell_1$ 距離、`T10` Banach 縮小 4 段ループフィルタ $L_{\text{step}}=0.5 < 1$）を加えた **10 課題**上で、以下 **4 アーム**を同一条件（`max_turns=6`, `temperature=0.0`, `max_tokens=1024`, ターゲット定数非開示）で比較した。

- **`arm1_finite_grid`**: 疎格子（`grid_n=3`）のスカラー誤差のみ。合格時に即停止し、後から連続 SISM で偽合格（`CE22`）を監査。
- **`arm2_cegis_sism`**: 連続 SISM＋マルチ証人 `witness_bundle`（PR #9 ベースライン）。
- **`arm3_ir_simplified_cegis`**: ターン間で M1 の `nerune-neir simplify --audit-identifiability` を呼び出し、認証済みの最小正規化 Cerune ソースと隠れ対称性欠損を LLM へフィードバック。
- **`arm4_tool_augmented_ir_cegis`**: **LLM は離散的な Cerune プログラム構造（構文・`relu` 項構成・有界ループ修復）のみを担当**し、連続浮動小数点リテラルの適合は純 NumPy ソルバ（Nelder-Mead＋減衰 Gauss-Newton＋Differential Evolution）へ委譲。**アンチリーク契約**: ソルバは `spec_source` を一切受け取らず、検証器が返した累積の観測反例 `(x_i, spec(x_i))` のみを参照し、出力は必ず `nerune-neir simplify` と **フェイルクローズド連続 SISM 検証**を通過しなければ受理されない（単体テスト [`test_verified_iwsp_m3_ablation.py`](../../experiments/model_semantic_ir/test_verified_iwsp_m3_ablation.py) で関数シグネチャ非参照を検証済み）。

### 4.2 全 120 実測試行（4B / 7B RTX 3070 + 14B Colab T4）の結果

ローカル凍結記録は [`observations_m3_iwsp_ablation_local.json`](../../experiments/model_semantic_ir/observations_m3_iwsp_ablation_local.json)（80 試行）、Colab T4 14B 凍結記録は [`observations_m3_iwsp_ablation_colab_14b.json`](../../experiments/model_semantic_ir/observations_m3_iwsp_ablation_colab_14b.json)（40 試行、Colab 原本 SHA-256 `135cb8439192fb9e8d715757bf9f23f3549cd3bc5ec6345b90f3b07370de5d3f`、終了後 `ollama serve` 停止・`nvidia-smi` `0 %, 0 MiB` 確認済）である。

| モデル（実行環境） | `arm1` 有限格子 | `arm2` SISM CEGIS | `arm3` + IR 単純化 | `arm4` + IR + 観測反例ソルバ + SISM |
| --- | --- | --- | --- | --- |
| `gemma3:4b`（RTX 3070） | `0/10`（偽合格 `1/1`, `114.5s`） | `0/10`（偽合格 `0/0`, `123.1s`） | `0/10`（偽合格 `0/0`, 平均 params `11.12→9.38`） | **`6/10`**（偽合格 **`0/6`**, 合格平均 `1.0` 呼出, `69.9s`） |
| `qwen2.5-coder:7b`（RTX 3070） | `1/10`（偽合格 `1/2`, `87.8s`） | `2/10`（偽合格 `0/2`, `89.5s`） | `1/10`（偽合格 `0/1`, 平均 params `10.5→10.1`） | **`9/10`**（偽合格 **`0/9`**, 合格平均 `1.11` 呼出, `38.2s`） |
| `qwen2.5-coder:14b`（Colab T4） | `0/10`（偽合格 `1/1`, `449.4s`） | `3/10`（偽合格 `0/3`, 最大 **`141p`**, `465.0s`） | **`4/10`**（偽合格 `0/4`, 最大 **`17p`**, 平均 `23.7→10.3p`） | **`9/10`**（偽合格 **`0/9`**, 合格平均 **`1.0`** 呼出, **`159.6s`**） |
| **3 スケール合計（120 試行）** | **`1/30 (3.3%)`**（偽合格 **`3/4 = 75.0%`**） | **`5/30 (16.7%)`**（偽合格 **`0/5 = 0.0%`**） | **`5/30 (16.7%)`**（偽合格 **`0/5 = 0.0%`**） | **`24/30 (80.0%)`**（偽合格 **`0/24 = 0.0%`**） |

### 4.3 3 つの科学的発見（肯定結果と否定結果の双方）

1. **`CE26` 抑止の直接因果実証（14B `T5`）**: `qwen2.5-coder:14b` は `arm2` で再び `T5` を **141 パラメータまで膨張させて失敗**（`max_diff_ub = 3.9694`）した一方、`nerune-neir simplify` のみを追加した `arm3`（10 課題合計の単純化時間わずか **`0.107s`**）では **ピーク 9 パラメータ・2 ターンで厳密 `0.0` に到達**した。これはモデル規模ではなく Semantic IR 単純化パスそのものが `CE26` 膨張を断ち切る因果的証拠である。
2. **モデル容量との交互作用と責務分離の威力（`arm3` vs `arm4`）**: 4B・7B では `arm3` 単独で平均パラメータ数は低下したものの数値連立の壁を越えられず合格率は上がらなかった（7B は `T8` で微減）。しかし離散構造（LLM）と連続係数適合（観測反例限定ソルバ）と連続認証（SISM）を分離した `arm4` では、**4B でも `0% → 60%`、7B/14B で `90%`** へ跳ね上がり、`T5` は全スケールで厳密 `return 0.0;` へ収束、さらに 14B の LLM 推論時間は **`2.91×` 短縮**された。一方で `gemma3:4b` が 4 課題で構文・構造を崩して失敗した事実は、`arm4` が LLM をバイパスしておらず離散構造生成能力を本質的に要求することの裏付けである。
3. **新規発見した正直な失敗境界：`T9` における正規化と編集自由度のトレードオフ**: `T9_iwsp_2d_abs_l1_synth` は **4B・7B・14B 全スケールで `arm4` でも未解決**となった。トレースを解剖したところ、スターターの `relu(x0 - 0.0) + relu(0.0 - x0)` に対し `nerune-neir simplify` が `T104` 半球反転を適用して `relu(x0)` へ簡約し、**明示的な `- 0.0` リテラルを消去してしまった**結果、後続ソルバから節点移動（`0.0 → 0.25, -0.3`）の自由度が失われていた。ここから「**評価・検証用の最小正規形（ゼロオフセット除去）と、最適化用の編集テンプレート（明示オフセット枠の保持）は分離すべき**」という一般設計則が得られた。

---

## 5. M4：異種モデル間 S2 意味移植と `CE24` 実モデル検証

[`run_m4_cross_model_s2_transfer.py`](../../experiments/model_semantic_ir/run_m4_cross_model_s2_transfer.py) は、重みも次元も正規化も活性化関数も異なる 3 系統の実学習済み Transformer（`GPT-2 Small [LN+GELU, d=768, L=12]`、`Qwen2.5-0.5B [RMSNorm+SwiGLU, d=896, L=24]`、`SmolLM2-135M [RMSNorm+SwiGLU, d=576, L=30]`）間で、ソース側からブラインド抽出したモデル非依存 S2 契約（`nerune-common-semantic-ir-v1`、Python・Pure Rust `nerune-neir verify-s2` 両合格）を 4 方向へ移植し、RMSNorm ターゲット上で予測反例 **`CE24` 対照実験**を実行した（[`observations_m4_cross_model_s2_transfer.json`](../../experiments/model_semantic_ir/observations_m4_cross_model_s2_transfer.json)）。

| 移植方向（ソース抽出純度） | S2 適応未見 6th テンプレート（Pair / Top-1） | S2 適応 不変 $I$ 逆転 / L1 | S2 適応 OOD `ΔPPL` | `CE24` 対照：実 OOD スパイク比 / ナイーブ S1 加算 `ΔPPL` | `3×` 動径ストレス（加算 vs 斉次 `T95`） |
| --- | --- | --- | --- | --- | --- |
| **`Qwen2.5-0.5B → GPT-2 Small`**（純度 **`1.000`**） | **`100.0% (8/8)` / `75.0% (6/8)`** | `0/6` / **`0.000000`** | **`0.000000`** (`84.21→84.21`) | N/A（LayerNorm ターゲット） | N/A |
| `Qwen2.5-0.5B → SmolLM2-135M`（純度 `1.000`） | `50.0% (4/8)` / `0.0%` | `0/6` / `0.000004` | **`-0.005437`** (`65.62→65.62`) | **`3.0255×`** / **`+38,500.23`**（`max_bos_delta=2445.3`） | **`35,211.6`** vs **`0.000000`**（`0.00144→0` 収縮） |
| `GPT-2 Small → SmolLM2-135M`（純度 `0.825`） | `50.0% (4/8)` / `0.0%` | `0/6` / `0.000008` | **`-0.001804`** (`65.62→65.62`) | **`3.0255×`** / **`+43,772.95`**（`max_bos_delta=2386.6`） | **`34,402.2`** vs **`0.000000`**（`0.00101→0` 収縮） |
| `GPT-2 Small → Qwen2.5-0.5B`（純度 `0.825`） | `50.0% (4/8)` / `50.0%` | `0/6` / `0.000440` | `+13.434590`（ソースノイズ伝播） | `1.4945×` / `0.0000`（閾値未満で沈黙） | **`3,501.0`** vs **`0.000000`** |

すべての移植で Read-Only 元重み SHA-256 保全および可逆アンリンク誤差 **`0.0`** を確認した。ここから次の 4 点が明確に切り分けられた。

1. **クリーンな S2 契約の異種アーキテクチャ移植成功**: `Qwen2.5-0.5B`（RMSNorm+SwiGLU）から抽出した純度 `1.000` の S2 契約は、`GPT-2 Small`（LayerNorm+GELU）へ重み・次元共有ゼロのまま移植され、未見第 6 テンプレート対比較 **`100%`**・不変 $I$ L1 誤差 **`0.0`**・OOD **`ΔPPL = 0.0`** を達成した。
2. **`CE24` と `T95` の実モデル定量実証**: 実 OOD 散文で `3.0255×` の BOS ノルムスパイクを持つ `SmolLM2-135M` では、LayerNorm 風 S1 加算ゲートが即座に **`ΔPPL = +38,500〜+43,773`** へ崩壊する一方、S2 適応無バイアス斉次 SwiGLU は **`ΔPPL ≈ 0`** かつ `3×` 動径ストレスで負裾が厳密収縮（`T95`）した。また `Qwen2.5-0.5B` では実 OOD スパイクが `1.4945×`（閾値未満）のため通常散文では発火せず、`3×` 強制ストレスでのみ加算側が `3,501.0` へ爆発するという、柱 2 の崩壊基準 $\kappa_t c_t > \tau$ と完全に整合する挙動を示した。
3. **正直な 3 つの限界境界**: (a) ソース側ブラインド抽出にノイズがある場合（`GPT-2 Small` `L8 END` 純度 `0.825`）、S2 契約経由でターゲット側へ誤ラベルが伝播する；(b) 小規模ターゲット（`SmolLM2-135M`, `d=576`）ではクリーンな `1.000` 契約を与えても最終層に十分な線形分離がないため未見テンプレート汎化は `50%` に留まる；(c) 開語彙エンティティブリッジ（`H8`）に対する低ランク S2 移植要求は `UNSUPPORTED_LOW_RANK_TRANSFER_FOR_OPEN_VOCAB_ENTITY` でフェイルクローズド拒否される。

---

## 6. M5：Paletta 6 経路暗号検証と Luve 読み取り専用証拠仕様

M1–M2 で確立した等価縮約と反例群（14B `T5` `141p ≡ 22p`・`T101`–`T103`・`CE23`・`CE24`・`CE25`・Telgarsky 深さ 2 証人）を、単一ファイル・2,907 バイト・`import` 文字列ゼロの自己完結 Cerune プログラム [`examples/paletta/simplify_ce/program.ceru`](../../examples/paletta/simplify_ce/program.ceru) として作成し、未改変の [Paletta](https://github.com/Cerune-Lang/Paletta)（固定許可ピン `b72d5af0dc002244b0ccc4669ecf070c690d8fe90e9cd2b3a8287b89b9879c40`、最新 `configure` の `output_bytes = 135168`）で `verify` と暗号 `replay` を実行した。

- 既存 `nerune-diff-verify`（`examples/paletta/`）と新規 `nerune-simplify-ce`（`examples/paletta/simplify_ce/`）の **全 2 ケース × 6 経路（`hir`, `mir`, `ssa`, `vm`, `saved-ir`, `saved-vm`）** で `exit: 0`, `status: "matched"`, `agreement: true`, `passed: true` を確認（[`examples/paletta/simplify_ce/program.record.json`](../../examples/paletta/simplify_ce/program.record.json)）。
- [Luve](https://github.com/Cerune-Lang/Luve) の `luve-evidence` 原則（生パスや任意変更権を出さず、検証済み定型要約のみを読み取り専用公開する設計）に準拠し、Paletta 6 経路記録・Lean 4 136/136 監査・5 ファミリー反例分類・M3/M4 凍結 JSON ダイジェストを束ねる [`build_luve_evidence_bundle.py`](../../experiments/model_semantic_ir/build_luve_evidence_bundle.py) と [`examples/paletta/evidence_summary.json`](../../examples/paletta/evidence_summary.json) を整備した（詳細仕様: [`docs/specs/nerune-paletta-luve-evidence.ja.md`](../specs/nerune-paletta-luve-evidence.ja.md)）。

---

## 7. まとめと今後の課題

一連の M1–M5 により、Nerune は「モデル規模を上げて反復回数を増やす」方向ではなく、**反例の構造分類 → 新規反例の予測 → Lean 4 機械化 → Semantic IR 等価単純化 → 離散構造と連続数値の責務分離 → 異種モデル間 S2 移植 → Paletta/Luve 暗号証拠化**という再現可能な科学サイクルを一周完走した。一方で、正規化と編集自由度の両立（M3 `T9` のゼロオフセット枠保持）、ソース抽出純度の自律監査（M4 `GPT-2`）、および未解決の証明義務 `OPEN-1`〜`OPEN-6`（実 `cerune-lang` HIR 結合・超越関数厳密誤差・`FloatLib` ビット厳密丸め・一般深さ標準形）は明確な次期課題として残している。
