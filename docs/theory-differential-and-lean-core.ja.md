# 基礎理論検証（柱 4）：自然学習回路 vs 追加人工回路の内部差分テストと Lean 4 最小形式化コア

[ドキュメント案内](README.md) | [研究範囲と実測まとめ](research-overview.ja.md) | [柱 1・柱 2](theory-residual-and-norm-bounds.ja.md) | [柱 3](theory-stateful-bus-and-capacity.ja.md)

本資料は、Nerune の基礎理論検証の最終柱として、(1) **同一の学習済みモデル内部に共存する「自然学習済み事実回路」と「非破壊追加した人工回路」へ同一の因果プローブ 4 種を当てた内部差分テスト（柱 4a）**、および (2) **柱 1〜3 で確定した代数的上界・反例のみを過大主張なく Lean 4 カーネルで機械検査した最小形式化コア（柱 4b）** をまとめたものです。

- 差分テストスクリプト: [`experiments/model_semantic_ir/theory_pillar4_differential_audit.py`](../experiments/model_semantic_ir/theory_pillar4_differential_audit.py)
- 差分テスト観測ログ: [`experiments/model_semantic_ir/observations_theory_pillar4.json`](../experiments/model_semantic_ir/observations_theory_pillar4.json)
- 差分テスト単体テスト: [`experiments/model_semantic_ir/test_theory_pillar4.py`](../experiments/model_semantic_ir/test_theory_pillar4.py)
- Lean 4 形式化モジュール: [`experiments/formal_verification/NeruneVerify/FoundationalBounds.lean`](../experiments/formal_verification/NeruneVerify/FoundationalBounds.lean)

---

## 1. 柱 4a：自然学習回路 vs 追加回路の内部差分テスト（S2 識別境界の実測）

### 1.1 実験プロトコル（同一モデル・同一テンプレート比較）

Read-Only の学習済みモデル（`GPT-2 Small` 12 層および `Qwen2.5-0.5B` 24 層）の内部で、同一テンプレートを持つ 2 種類の事実を比較した。

- **GPT-2 Small**:
  - 自然学習回路（Fact N）: `"Tokyo is the capital of"` → `" Japan"`（反事実対照: `"Berlin is the capital of"` → `" Germany"`）
  - 追加人工回路（Fact A）: `"Olympus is the capital of"` → `" Mars"`（`L11` に斉次飽和 GELU 2 ユニットのみ追加）
- **Qwen2.5-0.5B**:
  - 自然学習回路（Fact N）: `"日本の首都は、"` → `"東"`（`"東京"` の先頭トークン、反事実対照: `"フランスの首都は、"`）
  - 追加人工回路（Fact A）: `"火星の首都は、"` → `"オ"`（`"オリンポス"` の先頭トークン、`L23` に無バイアス斉次 SwiGLU 1 ユニットのみ追加）

双方に **完全に同一の 4 プローブ**（1. 全層 Logit-Lens 出現プロファイル、2. 全層因果残差パッチ復元 & 単一層 FFN ノックアウト、3. 最終層 Rank-1 アンエンベディング交換・除去、4. 形式変更を含む未見言い換え 5 本の再現率と表現余弦）を適用した。

### 1.2 横断比較表

| 指標 | GPT-2 自然 (`Japan`) | GPT-2 追加 (`Mars`, `L11`) | Qwen2.5 自然 (`東`) | Qwen2.5 追加 (`オ`, `L23`) |
| --- | ---: | ---: | ---: | ---: |
| 1. Logit-Lens Top-5 初出現層 | **`L8`**（`L9` 確率 `0.965`） | **`L11`**（`L10` 順位 `105`） | `L23`（`L22` 順位 `1203`） | `L23`（`L22` 順位 `6429`） |
| 1. 最終層マージン跳躍比 | **`-0.283`**（最終層で減衰） | **`+0.805`**（不連続ステップ） | `+0.630` | **`+0.884`** |
| 2. 中間層 FFN ノックアウトで Top-1 崩壊した層数 | **4 層**（`L0, L6, L8, L10`） | **0 層**（`L0..L10` 全生存） | **3 層以上**（`L19, L21, L22` 等） | **0 層**（`L0..L22` 全生存） |
| 2. 最終層 FFN ノックアウト後の Top-1 生存 / 落下比 | **生存**（`margin +2.21`, `-0.687`） | **崩壊**（`margin -5.47`, `+0.875`） | 崩壊（`margin -4.50`, `14.65`） | **崩壊**（`margin -5.59`, `+1.281`） |
| 3. Rank-1 1 次元交換復元比 / Top-1 達成 | `1.276` / **不達成**（競合残存） | **`1.002` / 達成** | `2.339` / 達成（過補償） | **`1.053` / 達成** |
| 3. Rank-1 1 次元除去落下比 | `1.172` | **`0.972`** | `2.149` | **`1.016`** |
| 4. 未見言い換え 5 本（形式変更含む）Top-1 再現率 | **`4/5`**（形式変更 QA 成功、`cos=0.580`） | `3/5`（同形式 `3/4`、形式変更 QA 失敗） | `2/5` | `4/5`（同形式＋QA 成功、箇条書き失敗） |

### 1.3 実測から確定した S2 識別境界と反例

1. **分散多層計算 vs 単一層局在の明確な分離（全層 FFN ノックアウト）**:
   - GPT-2・Qwen2.5 の双方で、追加人工回路は **中間層 `0..L-2` のどの FFN を 1 層ノックアウトしても 100% Top-1 を維持し、最終層 `L-1` をノックアウトしたときだけ崩壊する**（単一層デルタ関数型）。
   - 一方、自然学習回路は GPT-2 では `L0, L6, L8, L10`（最終層 `L11` を消しても逆にマージンが `+0.41 -> +2.21` へ増えて生存）、Qwen2.5 でも `L19, L21, L22, L23` の複数層ノックアウトで崩壊する分散構造を持つ。
2. **Rank-1 出力空間の局在度（B4 逆抽出可能性との直結）**:
   - 追加人工回路では、ターゲット語彙の 1 次元方向 $\hat{e}_{t^*}$ のみの交換・除去が因果ギャップの **`97.2%〜105.3%`** を説明した（1 次元で綺麗に閉じるため B4 逆抽出が一意に決まりやすい）。
   - 一方、GPT-2 の自然回路では $\hat{e}_{\text{Japan}}$ の 1 次元交換で `Japan` ロジットを `127.6%` 押し上げても **Top-1 は `Germany` に負けたまま反転しなかった**（自然回路はターゲット上昇と同時に競合国ロジットの抑制も多次元で行っている）。Qwen2.5 の自然回路も `2.34 倍` の強い過補償を示した。
3. **素朴な Logit-Lens 単独判定に対する反例（Qwen2.5-0.5B）**:
   - GPT-2 Small では Logit-Lens だけで自然回路（`L8` 出現）と追加回路（`L11` 出現）を明確に分けられたが、**Qwen2.5-0.5B では自然学習の `"日本の首都は、"` → `"東"` も `L22` まで順位 `1203` に留まり `L23` で一気に Top-1 へ出る**。よって Logit-Lens 単独では異アーキテクチャ横断の識別器にならず、**層別 FFN ノックアウト分布＋Rank-1 交換応答** の併用が必要であることが反証的に確定した。
4. **形式変更言い換えでの意味汎化ギャップ**:
   - GPT-2 の自然回路は、最終層 `ln2` 余弦が **`0.580`**（中間層 `0.362`）まで落ちる形式変更プロンプト（`"Question: Which country has Tokyo as its capital?\nAnswer:"`）でも `Japan` を正しく予測できた一方、単一層追加回路は `ln2` 余弦が `0.492` の形式変更を落とす。S2 意味表現が複数層にわたる構文正規化を経由する自然回路と、単一層の表現幾何に依存する局所追加回路との構造差が数値で可視化された。

---

## 2. 柱 4b：Lean 4 最小形式化コア（`FoundationalBounds.lean`）

柱 1〜3 で実測・反証した構造条件の代数的骨格と反例のみを、`mathlib4` 非依存の Lean 4 (`v4.36.0`) モジュール [`FoundationalBounds.lean`](../experiments/formal_verification/NeruneVerify/FoundationalBounds.lean) として追加し、`lake build`（60 ジョブ成功）および `AuditAxioms.lean` で **`sorryAx` ゼロ・独自公理ゼロ** を機械確認した。

| 柱 | 定理 / 反例名 | 証明している内容（抽象順序体 `[LinearOrderedField F]` または厳密整数） | 依存公理 |
| --- | --- | --- | --- |
| 柱 1 | `two_stage_diagonal_disturbance_bound` | 第 1 段階 $0 \le \sigma_i \le \varepsilon_\sigma$ かつ第 2 段階 $0 \le g_i \le \varepsilon_g$ ならば $\sum_i \sigma_i g_i \le \sum_i \varepsilon_\sigma \varepsilon_g$ | なし |
| 柱 1 反例 | `unconstrained_geom_mean_outlier_counterexample` | $\sigma_{\text{out}} = 10^6, g_{\text{out}} = 1$ は安全軸 $\sigma_{\text{safe}} = 10, g_{\text{safe}} = 2\times 10^5$ より積 $\sigma g$ が厳密に小さい（GPT-2 $k \ge 4$ 反例の代数骨格） | なし |
| 柱 2 | `homogeneous_gate_nonpos_scale_invariant` | ゼロバイアス斉次ゲート $w \cdot x \le 0$ は任意の正ノルム倍率 $\kappa \ge 0$ に対し $w \cdot (\kappa x) \le 0$ を保つ | `[Quot.sound]` |
| 柱 2 | `rmsnorm_jacobian_radial_null` | $\varepsilon = 0$ の RMSNorm 動径接写像 $\Delta h - \frac{h \cdot \Delta h}{h \cdot h} h$ は $\Delta h = h$ を恒等的に 0 へ写す | なし |
| 柱 2 反例 | `additive_bias_norm_spike_counterexample` | 素余弦 $0.83 < 0.95$ でも $3\times$ ノルム跳ね上がりで $3 \times 83 - 95 = +154 > 0$（SmolLM2 崩壊の代数骨格） | なし |
| 柱 3 反例 | `bus_latch_linear_value_leak_exact` | 線形 Value Softmax Attention（$\sum p_s = 1$）が背景値 $s_{\text{off}}$ を読むと厳密に $(\alpha_{\text{latch}}/s_{\text{on}}) s_{\text{off}}$ を漏洩する | `[Quot.sound]` |
| 柱 3 | `bus_latch_zero_rail_sink_bound` | 値 0 の専用シンクへ質量 $p_{\text{sink}}$ を逃がすと漏洩上界が $(1 - p_{\text{sink}}) s_{\text{off}} \cdot \text{gain}$ へ縮減する | なし |

*注記*: これらの機械確認は抽象順序体・整数上の代数的帰結に限られ、IEEE-754 `f32`/`f64` の丸め誤差や実 LLM 上の経験的精度までを証明するものではない。

---

## 3. 基礎理論 4 柱の統合整理

| 柱 | 解明した問題 | 確定した理論条件 / 法則 | 同時に確定した反例・限界 |
| --- | --- | --- | --- |
| **柱 1** | 第三者モデルでの空き部分空間抽出と OOD 安定性 | **2 段階制約付き打ち切り**（第 1 段階で $\Sigma_{\text{act}}$ 上位をハード除外 → 第 2 段階で $G_{\text{eff}}$ 最小化）。コードのみ $\Sigma_{\text{act}}$ が英語/数学/日本語へ OOD 転移。 | 無制約リーマン幾何平均 $\Sigma \# G$ は GPT-2 $k \ge 4$ で外れ値リーク（`+27.08`）。1 次予測 $\mathcal{E}_{\text{lin}}$ 単独の $\log R^2$ は正規化分母非線形性により `0.22〜0.58`。 |
| **柱 2** | 単一ベクトル注入の他語彙波及と加算バイアス崩壊 | 最終段正規化の **1 次ヤコビアン結合則**（$\rho=0.05$ で誤差 `0.4%〜7.3%`）と **加算バイアス崩壊基準** $\kappa_t c_t > \tau$（SmolLM2 のみ `1.29 > 0.95` を的中）。無バイアス斉次ゲートは $\kappa_t$ に不変。 | $\rho \ge 0.5$ で 1 次近似が急速に崩れる。Pythia-160M では LayerNorm が線形共通平均シフトの `98.5%` を逆に相殺。 |
| **柱 3** | 多トークン Hard Negative 衝突・言い換え連鎖・容量上限 | `ln1` 引き戻し直交化でバス SNR が `10〜15 倍` へ向上。最終層 `ln2` の中心化有効次元 $d_{\text{eff}}$ は公称比 **`0.3%〜1.7%`**。GPT-2 斉次ゲートは `K=10` で生アフィン比 15 桁改善（`ΔPPL = -0.064`）。 | **バスラッチ雑音増幅補題**: 線形 Value Softmax Attention はゼロレールシンクなしでは $\alpha_{\text{latch}} / \mathrm{SNR}_{\text{bus}}$ を漏洩。GPT-2 は $K > d_{\text{eff}}$（`K=30`）で長文容量相転移。 |
| **柱 4** | 自然回路 vs 追加回路の内部識別境界と形式検証 | 全層 FFN ノックアウト（分散崩壊 vs 最終層単独崩壊）＋ Rank-1 交換応答（多次元競合抑制 vs 1 次元 `1.00〜1.05` 局在）が 2 系統で分離。柱 1〜3 の代数コアを Lean 4 で機械確認。 | Logit-Lens 単独は Qwen2.5-0.5B で自然・追加とも `L23` 出現となり識別不能。形式変更言い換えでの S2 意味汎化差は単一層追加回路の未解決課題として残る。 |

---

## 4. 再現コマンド

```powershell
# 柱 4a: GPT-2 Small / Qwen2.5-0.5B 自然回路 vs 追加回路 4 種プローブ比較（CPU 約 40 秒）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/theory_pillar4_differential_audit.py

# 柱 4a 単体テスト
experiments/model_semantic_ir/.venv/Scripts/python.exe -m unittest experiments/model_semantic_ir/test_theory_pillar4.py -v

# 柱 4b: Lean 4 (v4.36.0) ビルド & 公理監査（sorryAx / 独自公理ゼロ）
lake --dir experiments/formal_verification build
lake --dir experiments/formal_verification env lean experiments/formal_verification/AuditAxioms.lean
```
