# Model Semantic IR と双方向コンパイラ検証の深化：任意深さ・多出力変換、連続領域差分検証（SISM）、隠れ対称性監査、および Cerune / Paletta / Lean 4 統合検証

日本語 | [English](model-semantic-ir-bidirectional-verification.en.md)

[ドキュメント案内](../README.md) | [実 LLM Verified-iWSP 実測](verified-iwsp-real-llm-cegis.ja.md) | [研究範囲・実測・反例](../research-overview.ja.md) | [参考文献一覧（REFERENCES.md）](../../REFERENCES.md) | [双方向コンパイラ README](../../experiments/bidirectional_compiler/README.md) | [Lean 4 検証 README](../../experiments/formal_verification/README.md)

---

## 要旨（Executive Summary）

ニューラルネットワークを「ブラックボックスな重み行列」ではなく、**プログラム（Cerune Source / HIR）⇄ 中間表現（Model Semantic IR / NEIR）⇄ ネットワーク重み**として双方向に変換・監査・局所編集する試みは、近年の**トロピカル幾何・区分線形（CPWL）表現論**、**深層 ReLU 識別可能性・隠れ対称性理論**、**連続領域ニューラル差分検証（Differential Verification）**、**機械的解釈可能性・因果抽象（MIB / Circuit Tracing / Tracr-Injection）**、および**零空間射影型モデル編集（AlphaEdit）**の交差点に位置している。

本記事では、2018〜2026 年の最新関連研究をサーベイ・検証した上で、Nerune の双方向コンパイラ検証基盤を「有限格子点のサンプリングテスト＋2 隠れ層・単出力」から次の **5 つの軸**へ拡張した実装・実験・形式証明の全容を報告する。

1. **任意深さ（$L \ge 1$）・多出力（$m \ge 1$）Cerune HIR ⇄ `DeepReLUMLP` ⇄ Cerune Source 双方向コンパイラ**（[`deep_model.rs`](../../experiments/bidirectional_compiler/src/deep_model.rs)）および **Theorem T8 `f64` 安全マージン付き深層 Dead 鎖認証**（Audit Finding #1 / CE3 対策）。
2. **連続領域差分翻訳検証器（Continuous-Domain Differential Translation Validator）**（[`diff_verify.rs`](../../experiments/bidirectional_compiler/src/diff_verify.rs)）：Naive Independent IBP・ReluDiff 型 Coupled Differential IBP・**Scale-Invariant Symbol Matching（SISM）付き Differential Zonotope**＋Branch-and-Bound＋VeryDiff 型 Margin-Certified Top-1 等価性認証を Pure Rust（外部数値依存ゼロ）で実装。
3. **深層 ReLU 局所識別可能性・隠れ対称性監査器（`OPEN-5` の定量的・形式的境界確定）**（[`identifiability.rs`](../../experiments/bidirectional_compiler/src/identifiability.rs)）：ReLU キンク測度零フィルタ＋One-Sided Jacobi SVD により、$L \ge 2$ で置換・正スケーリング以外の隠れ対称性（Grigsby et al., ICML 2023）が生じる境界を Rust / Python / Lean 4 の 3 層で完全一致検証。
4. **AlphaEdit 零空間射影 vs ROME vs Nerune Read-Only スロットの相補的境界検証**（[`run_research_bidir_audit.py`](../../experiments/model_semantic_ir/run_research_bidir_audit.py)）：既知保存集合 $K_0$ への厳密保存だけでなく、未見直交 OOD キー漏洩と零空間容量崖（$n_0 \to d$）を数値・Lean 4 反例の両面から実証。
5. **Cerune ネイティブ検証ライブラリ（Luve 参照）＋ Paletta 6 経路暗号検証・リプレイ＋ Lean 4 新規 9 命題機械化**：[`src/diff_verify.ceru`](../../src/diff_verify.ceru)・[`examples/paletta/program.ceru`](../../examples/paletta/program.ceru) が `hir / mir / ssa / vm / saved-ir / saved-vm` 全 6 経路で `agreement: true, passed: true` を達成し、[`BidirectionalDiffVerify.lean`](../../experiments/formal_verification/NeruneVerify/BidirectionalDiffVerify.lean) の 6 定理＋3 反例（`T86`〜`T91`, `CE17`〜`CE19`）を加えた **114/114 宣言**を `sorryAx` ゼロ・独自公理ゼロで検証した。

> **科学的誠実性（Scientific Honesty）の原則**
> 本記事は、(a) Lean 4 カーネルによる抽象順序体上の普遍的代数証明、(b) 連続有界箱上の抽象解釈（IBP / Zonotope）による健全な上界認証、(c) 有限点・有限試行による経験的実測、および (d) 未解決の証明義務（`OPEN-1`〜`OPEN-6`）を厳密に区別する。既知の数学的性質（ReLU の 1-Lipschitz 性や正斉次性、トロピカル分解、零空間射影など）の新発見は主張せず、それらが双方向コンパイラの翻訳検証・編集契約・反例境界としてどう噛み合うかを再現可能なコードと証跡で示す。

---

## 1. 全体アーキテクチャと検証スタック

Nerune の新しい双方向コンパイラ検証パイプラインは、Cerune 言語フロントエンド（実 HIR）から深層 MLP、連続領域差分検証、識別可能性監査、Paletta 6 経路暗号検証、および Lean 4 機械証明までを一貫して接続する。

```mermaid
flowchart LR
  SRC["Cerune Source (.ceru)"] -->|"cerune_lang::compile_to_ir"| HIR["Typed Cerune HIR"]
  HIR -->|"compile_arbitrary_depth_hir_to_deep_mlp\ncompile_multi_output_hir_to_deep_mlp"| MLP["DeepReLUMLP (L >= 1, m >= 1)"]
  MLP -->|"reconstruct_deep_cerune_source\n(Pos-Scale Canon + T8 IBP Prune)"| SRC2["Reconstructed Cerune Source"]
  MLP -->|"emit_nerune_deep_mlp_ceru_module"| CERU["Nerune Cerune Library\n(4 Routes: IR/MIR/SSA/VM)"]
  MLP -->|"diff_verify.rs\n(Naive IBP / Diff-IBP / SISM Zonotope + BnB)"| DV["Continuous-Domain\nDifferential Certificate\n+ VeryDiff Top-1 Margin"]
  MLP -->|"identifiability.rs\n(Kink Filter + Jacobi SVD)"| ID["Jacobian Rank & Hidden\nSymmetry Audit (OPEN-5)"]
  CERU -->|"Paletta verify & replay"| PAL["paletta-record-v2\n6 Routes (incl. saved-ir/vm)"]
  DV -.->|"Soundness Theorems T86-T91\nCounterexamples CE17-CE19"| LEAN["Lean 4.36.0 Kernel\n(114/114, 0 sorryAx)"]
  ID -.->|"Universal Witness CE18"| LEAN
```

---

## 2. Model Semantic IR 関連研究サーベイ（2018〜2026）と Nerune への統合

[REFERENCES.md](../../REFERENCES.md) に一次文献の arXiv ID・発表会議・役割を反映した 5 つの研究系譜と、本研究での検証・実装との対応を整理する。

| 研究系譜 | 代表的文献（年・会議・arXiv） | 核心的知見 | Nerune での検証・実装・差分 |
| --- | --- | --- | --- |
| **1. トロピカル幾何・CPWL 表現** | Zhang, Naitzat & Lim (ICML 2018, `1805.07091`); Brandenburg, Loho & Montúfar (TMLR 2024, `2403.11871`) | ReLU ネットワークはトロピカル有理関数と厳密同型であり、$\max(a,b) = b + \operatorname{ReLU}(a - b)$ により区分線形関数を構成する。 | `T90` でトロピカル分解を機械化し、[`deep_model.rs`](../../experiments/bidirectional_compiler/src/deep_model.rs) の任意深さ $L \ge 1$・多出力 $m \ge 1$ HIR lowering へ実装。 |
| **2. 識別可能性・隠れ対称性** | Bona-Pellissier, Bachoc & Malgouyres (NeurIPS 2022, `2206.07424`; ML 2023, `2112.12982`); Grigsby, Lindsey & Rolnick (ICML 2023, `2306.06179`) | 深層 ReLU ネットワーク（$L \ge 2$）は自明な置換・正スケーリング以外の「隠れ対称性（hidden symmetries）」を正の測度で持ち得る。 | [`identifiability.rs`](../../experiments/bidirectional_compiler/src/identifiability.rs) に ReLU キンク除外付き One-Sided Jacobi SVD を実装し、R2 実験で深さ依存の欠損率を実測。さらに Lean 4 `CE18` で任意の非自明順序体上の普遍的反例を証明（`OPEN-5` の本質を確定）。 |
| **3. 連続領域・差分ニューラル検証** | Zhang et al. (NeurIPS 2018, CROWN, `1811.00866`); Paulsen et al. (ICSE 2020, ReluDiff, `2001.03662`); Eleftheriadis et al. (FORMATS 2022, NNEquiv, `2203.11629`); Teuber et al. (TACAS 2025, VeryDiff, `2410.20207`) | 2 つのネットワークを独立に区間伝播するとラッピング効果で破綻するが、差分を結合伝播し、マージン条件 $m > 2\varepsilon$ と組み合わせることで連続領域上の等価性・Top-1 一致を証明できる。 | [`diff_verify.rs`](../../experiments/bidirectional_compiler/src/diff_verify.rs) に Naive IBP・Coupled Diff-IBP・**SISM 付き Differential Zonotope**＋BnB＋VeryDiff Margin Top-1 を実装。`T87` / `T88` / `T89` / `CE17` を Lean 4 で機械化。 |
| **4. 機械的解釈可能性・コンパイル回路・通信マップ** | Lindner et al. (NeurIPS 2023, Tracr); Thurnherr et al. (2024, `2410.00061`); Vergara et al. (2025, Tracr-Injection, `2505.10719`); Anthropic (2025, Circuit Tracing); Mueller, Geiger et al. (ICML 2025, MIB, `2504.13151`); Wang (2026, `2608.22007`) | プログラムからの Transformer コンパイル・逆コンパイル、既存モデルへの機能注入、および因果抽象・アトリビューショングラフによる検証手法が急速に発展。 | Tracr-Injection が既存重みの学習的注入や再学習を要するのに対し、Nerune は Read-Only ベース重み無改変・NEIR v2 回路監査・Cerune 6 経路実行検証を統合。 |
| **5. 零空間射影型モデル編集** | Meng et al. (NeurIPS 2022, ROME); Fang et al. (ICLR 2025 Oral, AlphaEdit, `2410.02355`) | 更新行列 $\Delta W$ を既知保存キー $K_0$ の零空間 $P = I - K_0 K_0^+$ へ射影することで、逐次編集時の既存知識崩壊を抑制。 | R3 実験および Lean 4 `T91` / `CE19` により、AlphaEdit は $K_0$ 上で厳密保存する一方、(1) 未見直交 OOD キーへ漏洩し、(2) $\operatorname{rank}(K_0) \to d$ で容量崖に達する境界を実証。Nerune Read-Only スロットとの相補性を明確化。 |
| **6. Looped Transformer・iWSP（2025〜2026）** | Geiping et al. (NeurIPS 2025, Huginn, `2502.05171`); Zhu et al. (2025, Ouro, `2510.25741`); Jeddi et al. (ICLR 2026, LoopFormer, `2602.11451`); Li et al. (2026, DeepLoop, `2607.13491`); Wang & Reid (2026, `2609.01924`); Mehta et al. (2026, iWSP, `2611.18114`) | 重み共有ループ（Prelude→Recur×$R$→Coda）による潜在推論とテスト時計算スケーリング、残差スケーリング安定則、動的 Exit Gate、および LLM による勾配なし重みコード合成。 | [`looped_transformer.rs`](../../experiments/bidirectional_compiler/src/looped_transformer.rs)・[`src/nn/looped.ceru`](../../src/nn/looped.ceru)・R5 実験・Lean 4 `T96`〜`T100` / `CE21`〜`CE22` により、有界 `while` ループ双方向変換、$r$ ステップ連続領域差分検証、DeepLoop 安定性対比、および反例駆動の **Verified-iWSP（CEGIS）** を統合。 |

---

## 3. 任意深さ（$L \ge 1$）・多出力（$m \ge 1$）双方向コンパイラと Theorem T8 防御

### 3.1 任意深さ入れ子 ReLU と多出力 HIR の解析 Lowering

従来の [`experiments/bidirectional_compiler/src/deep_model.rs`](../../experiments/bidirectional_compiler/src/deep_model.rs) では、Cerune HIR からの多層 lowering は最大 2 隠れ層かつ単出力（$m = 1$）に限定されていた。今回、この制限を撤廃し、以下の 2 つの解析コンパイラを追加した。

- `compile_arbitrary_depth_hir_to_deep_mlp`: 任意深さ $L \ge 1$ の入れ子 `relu(...)` および連続インライン分岐 `if z > 0.0 { acc = acc + k * z; }` を含む純粋 Cerune HIR 関数を、最適化や近似を一切使わず解析的に `DeepReLUMLP` へ lowering する。
  - 深層で入力アフィン項 $a^\top x$ や上位層で作られた非負ヒンジ $\operatorname{ReLU}(z)$ を保持するため、各中間層に**正負スキップ対**（$\operatorname{ReLU}(u) - \operatorname{ReLU}(-u) = u$）と**ReLU 冪等パススルー**（$\operatorname{ReLU}^k(\operatorname{ReLU}(z)) = \operatorname{ReLU}(z)$）を自動配置する。
  - この代数恒等式は Lean 4 定理 **`T86`（`arbitrary_depth_skip_passthrough_exact`）** として任意の深さ $k \in \mathbb{N}$・任意の順序体 $F$ 上で普遍証明されている。
- `compile_multi_output_hir_to_deep_mlp`: 複数関数（`cls_y0 .. cls_y{m-1}`）からなる $m \ge 1$ 出力の深層 HIR を共通隠れ層ブロックへ統合し、`output_dim() == m` の `DeepReLUMLP` を生成する。
- `reconstruct_deep_cerune_source`: 任意の `DeepReLUMLP` から、(1) 層ごとの正スケーリング正規化（$\mathbb{R}_+^*$ 商、重み・バイアスを $s = \max(\|w\|_1, |b|)$ で正規化し次層列へ吸収）、および (2) **Theorem T8 外側丸め安全マージン付き IBP** による Dead ユニット除去・Always-On ユニットの線形畳み込みを経て、そのまま `cerune_lang` で再コンパイル可能な純粋 Cerune Source を復元する。

### 3.2 Theorem T8 IEEE-754 `f64` 安全マージン（CE3 / Audit Finding #1 の完全解消）

過去の監査（`AUDIT-1` / `CE3`）で発見した通り、ナイーブな丸め誤差無視の IBP 上界判定 `upper <= 0.0` は、`w = [1.0, 5e-17, 5e-17], b = -1.0, R = 1.0` のように `1.0 + 5e-17 == 1.0`（`f64` 最小 ULP 未満の吸収）が起きるケースで **誤って Dead と認定し、bias-first 順伝播で正の活性化を漏洩させる** 危険がある。

今回、`deep_model.rs` に `t8_row_f64_safety_margin` と `certify_deep_dead_chain_t8_margin` を実装した。さらに、多出力モデルの `certify_deep_dead_chain` に潜んでいた出力層列隔離検査（全出力行 $r \in \{0, \dots, m-1\}$ にわたり対象列が $0$ であることの確認）も修正した。

- Rust 回帰テスト [`tests/diff_verify_and_deep_tests.rs`](../../experiments/bidirectional_compiler/tests/diff_verify_and_deep_tests.rs) において、CE3 相当の `5e-17` 吸収モデルではナイーブ判定が誤認定する一方、T8 マージン認証が確実に拒否すること、および真の安全マージンを持つ深層モデルのみを受理することを確認した。
- 実 Nerune Library（[`src/nn/mlp.ceru`](../../src/nn/mlp.ceru)＋Quantelia）を用いた 3 クラス・2 隠れ層多出力モデルの Cerune 4 経路（`ir / mir / ssa / vm`）実行でも、Rust `forward_vec` と全経路が機械精度で一致することを確認した（[`nerune_lib_bridge.rs`](../../experiments/bidirectional_compiler/src/nerune_lib_bridge.rs)）。

---

## 4. 連続領域差分翻訳検証器と Scale-Invariant Symbol Matching（SISM）

### 4.1 なぜ有限格子点テストとナイーブ IBP では不十分なのか

従来の翻訳検証は「$21 \times 21$ 格子点上で $\max |f_A(x) - f_B(x)| \le 10^{-12}$」という有限サンプリングに留まっていた。しかし連続領域 $\mathcal{B} = [l, u] \subset \mathbb{R}^d$ 上では、未サンプルの ReLU 折れ曲がり近傍や領域隅に反例が潜み得る。

一方、2 つのネットワーク $f_A, f_B$ にそれぞれ独立して区間演算（Naive Independent IBP）を適用し $[l_A - u_B, u_A - l_B]$ を取ると、**完全に同一のネットワーク $f_A \equiv f_B$ に対してすら入力相関が失われて大きな非ゼロ上界を返す**（ラッピング効果；Lean 4 反例 **`CE17`**）。

### 4.2 3 種類の健全な抽象ドメインと SISM の定式化

[`experiments/bidirectional_compiler/src/diff_verify.rs`](../../experiments/bidirectional_compiler/src/diff_verify.rs) では、全演算に IEEE-754 `f64` 外側丸め余裕（T8 マージン）を組み込んだ 3 種類の連続領域抽象ドメインを実装した。

1. **Naive Independent IBP (`NaiveIndependentIbp`)**: ベースライン。
2. **Coupled Differential IBP (`CoupledDiffIbp`, ReluDiff 型)**: 同一トポロジの 2 モデル間で層ごとの区間 $[l_A, u_A], [l_B, u_B]$ と差分 $[d_l, d_u]$ を同時に伝播する。ReLU 通過時の差分変換は Lean 4 定理 **`T87`（`diff_ibp_relu_sound`）** で普遍健全性を証明した：
   $$\min(0, d_l) \le \operatorname{ReLU}(z_a) - \operatorname{ReLU}(z_b) \le \max(0, d_u) \quad (\text{where } d_l \le z_a - z_b \le d_u)$$
3. **SISM 付き Differential Zonotope (`DifferentialZonotope`)**: 構造が異なる 2 モデル（例：往復変換で Dead ユニット除去＋正スケーリング正規化を経た再構築モデル、あるいは異なる幅・異なる隠れ表現を持つモデル）の間でも、入力ノイズ記号 $\varepsilon_1, \dots, \varepsilon_d \in [-1, 1]$ の一次結合と独立誤差半径 `err` を共有して伝播する。
   - **Scale-Invariant Symbol Matching（SISM）**: モデル B の不安定（領域を跨ぐ）ReLU ニューロンのアフィン前活性化ゾノトープ $z_B$ が、モデル A 側で既に導入された不安定 ReLU 記号 $\eta_k$（参照前活性化 $z_{\text{ref}}$）に対し、正のスケール $s > 0$ を用いて
     $$z_B = s \cdot z_{\text{ref}} + r$$
     と表せるとき、$z_B$ に新しい独立ノイズ記号を増やすのではなく、同一の参照記号 $\eta_k$ を $s$ 倍で共有し、残差 $r$ の最大絶対値 $|r|_{\max}$ のみを `err` へ健全に吸収する。
   - この抽象化ステップの健全性は、ReLU の正斉次性（$\operatorname{ReLU}(s z) = s \operatorname{ReLU}(z)$）と 1-Lipschitz 性から直ちに導かれる普遍不等式（Lean 4 定理 **`T88`（`sism_scaled_relu_residual_sound`）**）によって保証される：
     $$\bigl|\operatorname{ReLU}(s z_{\text{ref}} + r) - s \operatorname{ReLU}(z_{\text{ref}})\bigr| \le |r| \qquad (\forall s \ge 0,\; \forall z_{\text{ref}}, r \in F)$$
   - さらに **Branch-and-Bound（BnB）領域分割**（最長辺分割）と反例探索、および **VeryDiff Margin-Certified Top-1 等価性**（Lean 4 定理 **`T89`**）を組み合わせ、$\min_{c \ne c^*} (f_A(c^*) - f_A(c)) > 2\varepsilon$ であれば全連続入力箱上で Top-1 分類結果の厳密一致を認証する。

### 4.3 実験 R1：連続領域差分検証ベンチマーク結果

[`experiments/model_semantic_ir/observations_research_bidir_audit.json`](../../experiments/model_semantic_ir/observations_research_bidir_audit.json)（再現スクリプト [`run_research_bidir_audit.py`](../../experiments/model_semantic_ir/run_research_bidir_audit.py)）の凍結実測値を以下に示す。

| ケース（R1） | 対象・検証領域 | Naive IBP 上界 | Coupled Diff-IBP 上界 | SISM Diff-Zonotope 上界（箱数） | 判定・Top-1 認証 |
| --- | --- | ---: | ---: | ---: | --- |
| **R1a: 同一深層モデル** | $2 \to 4 \to 4 \to 3$, $[-1,1]^2$ | `5.5795` | **`0.0`** | **`0.0`**（1 箱） | `verified_equivalent` / Top-1 認証（`margin=1.516`） |
| **R1b: Dead-Lane 局所編集（不変箱 $I$）** | $[-1, 0.35] \times [-1, 1]$ | `4.1633` | `2.23e-14` | **`0.0`**（1 箱） | `verified_equivalent` / Top-1 認証（`margin=2.347`） |
| **R1b: Dead-Lane 局所編集（全体箱）** | $[-1, 1]^2$（$E$ 領域を含む） | — | — | 反証済み（3 箱、具体反例差 `0.200`） | **`refuted_with_counterexample`**（偽合格なし） |
| **R1c: $10^{-3}$ 摂動 3 クラス分類器** | $2 \to 4 \to 4 \to 3$, $[-1,1]^2$ | `3.3138` | **`0.01374`**（**241.1× タイト**） | `0.09771`（17 箱、**33.9× タイト**） | `verified_equivalent` / **Top-1 認証**（`margin=4.062 > 2*0.0977`） |
| **R1d: 隠れ対称性証人ペア（$L=2$）** | `net_a` vs `net_b`, $[-4, 4]$ | `8.0000` | N/A（別パラメータ構造） | **`4.35e-14`**（11 箱） | **`verified_equivalent`**（異なる重み・異なる L0 折れ目でも連続等価認証） |

また、Rust 側 [`tests/diff_verify_and_deep_tests.rs`](../../experiments/bidirectional_compiler/tests/diff_verify_and_deep_tests.rs) では、**3 隠れ層（$L=3$）入れ子 ReLU Cerune HIR → `DeepReLUMLP` → 再構築 Cerune Source → 再コンパイル `DeepReLUMLP`** の異幅・異スケーリング往復変換に対し、SISM 付き Differential Zonotope が連続領域 $[-1, 1]^2$ 全体で $\le 10^{-10}$ の厳密等価性を自動認証することを確認した（SISM 導入前の独立ゾノトープでは 127 箱分割しても ReLU 折れ目交差により `0.00919` 残存していたギャップが、SISM により完全解消された）。

### 4.4 滑らか活性化（`Softplus` / `SiLU` / `tanh-GELU`）と Read-Only `SwiGLU` 残差オーバーレイへの拡張（実験 R4）

実 LLM（GPT-2 の `tanh-GELU`、Pythia の `GELU`、SmolLM2 / Qwen2.5-0.5B〜7B の `SwiGLU`）へ連続領域差分検証を拡張するため、[`smooth_diff_verify.rs`](../../experiments/bidirectional_compiler/src/smooth_diff_verify.rs)・[`src/diff_verify.ceru`](../../src/diff_verify.ceru)（`D7`・`D8`）・[`SmoothDiffVerify.lean`](../../experiments/formal_verification/NeruneVerify/SmoothDiffVerify.lean)（`T92`〜`T95`, `CE20`）を実装した。

- **非単調活性化と ReLU `[0, 1]` 勾配仮定の破綻（`CE20`）**: `SiLU` と `tanh-GELU` は負の極小値 $z^*$ に加え、変曲点 $\pm z_{\text{inf}}$（`SiLU`: $\pm 2.399357280515467$、`tanh-GELU`: $\pm 1.4185040087908285$）において微分値が **`+1.0998` / `+1.1290`（$> 1$）** および **`-0.0998` / `-0.1290`（$< 0$）** に達する（定理 T12 の微分恒等式 $\phi'(z) + \phi'(-z) = 1$）。したがって ReLU の $[0, 1]$ 1-Lipschitz 仮定を流用すると過小評価で**非健全**となる（例：`tanh-GELU(1.6) - tanh-GELU(1.2) = 0.4504 > 0.4000`）。
- **MVT Coupled Smooth Diff-IBP（`T92`）と 2 次タイトな Centered-Slope Smooth Diff-Zonotope（`T93`）**: 変曲点を含む厳密微分区間 $[s_l, s_u] = \phi'([\min(l_a, l_b), \max(u_a, u_b)])$ を用いた 4 隅区間乗算および中央勾配線形化
  $$\bigl|(\phi(z_b) - \phi(z_a)) - \lambda_{\text{mid}}(z_b - z_a)\bigr| \le \frac{s_u - s_l}{2}|z_b - z_a|$$
  により、同一モデルでは厳密 `0.0`、$10^{-3}$ 摂動 3 クラス分類器（$2 \to 4 \to 4 \to 3$, $[-1,1]^2$）では Naive IBP 比 **414×〜496× タイト**かつ VeryDiff Top-1 認証を全活性化で達成した。
- **Read-Only `SwiGLU` 残差オーバーレイ厳密相殺（`T94`）と 3× BOS ノルムスパイク対比（`T95`）**: $y_{\text{overlay}}(x) - y_{\text{base}}(x) = \sum_j w_{\text{down}, j}^{\text{add}} (\operatorname{SiLU}(g_j(x)) \cdot u_j(x))$ により凍結ベース FFN を誤差 `0.0` で厳密相殺し、不変箱上で Naive IBP（`16.312`）比 **276,556× タイト**な `5.90e-5` を認証した。さらに SmolLM2-135M で実測された 3 倍 BOS ノルムスパイク（$\kappa = 3$）下では、無バイアス斉次ゲート（$b_{\text{gate}} = 0$）が負裾へさらに深く収縮する（`gate_upper: -10.0 → -30.0`, `delta_ub: 3.63e-4 → 2.33e-12`）のに対し、加算バイアスゲート（$b_{\text{gate}} = -8.0$）は正反転して爆発する（`-1.0 → +13.0`, `0.223 → 10.400`）境界を連続領域上で確認した。

| ケース（R4） | Naive IBP 上界 | 結合 / 相殺検証上界 | 改善倍率 | 認証・挙動 |
| --- | ---: | ---: | ---: | --- |
| **R4a: `Softplus(2.0)` $10^{-3}$ 摂動（3 クラス）** | `6.3370` | **`0.01278`** | **496.0×** | Top-1 認証（`margin=0.940`）、同一モデル `0.0` |
| **R4a: `SiLU` $10^{-3}$ 摂動（3 クラス）** | `6.1701` | **`0.01489`** | **414.4×** | Top-1 認証（`margin=0.656`）、同一モデル `0.0` |
| **R4a: `tanh-GELU` $10^{-3}$ 摂動（3 クラス）** | `6.8580` | **`0.01618`** | **423.8×** | Top-1 認証（`margin=0.300`）、同一モデル `0.0` |
| **R4b: Read-Only `SwiGLU` 残差オーバーレイ（不変箱 $I$）** | `16.3124` | **`5.90e-5`** | **276,556×** | ベース FFN 厳密相殺（`T94`）；トリガ箱 $E$ で反証 |
| **R4c: 3× BOS スパイク（無バイアス斉次 vs 加算バイアス）** | — | **`2.33e-12`** vs `10.400` | — | 斉次は負裾収縮（`T95`）、加算バイアスは誤発火爆発 |

---

## 5. `OPEN-5` の定量的・形式的解明：深層 ReLU 識別可能性と隠れ対称性

Nerune の未解決課題 **`OPEN-5`** は「2 層以上（$L \ge 2$）の ReLU ネットワークにおける NN → SemanticIR 逆抽出の一意性・識別可能性」である。Bona-Pellissier et al. (NeurIPS 2022) および Grigsby, Lindsey & Rolnick (ICML 2023) の理論を Nerune に実装し、定量監査と機械証明の両面から境界を確定した。

### 5.1 解析的パラメータヤコビアンと One-Sided Jacobi SVD

パラメータ $\theta \in \mathbb{R}^P$ のネットワーク $f_\theta(x)$ に対し、ReLU の非微分キンク点（$|z| \le 10^{-12}$）を除外したバッチ $X$ 上で解析的ヤコビアン $J = D_\theta f_\theta(X) \in \mathbb{R}^{N \times P}$ を構成する。全隠れユニット数 $H$ に対する自明な正スケーリング自由度を差し引いた期待最大識別可能次元は $d_{\max} = P - H$ である。

- 当初、正規方程式 $J^\top J$ の固有値分解を試みたところ、条件数が二乗されて $\sqrt{\varepsilon_{\text{f64}}} \approx 1.5 \times 10^{-8}$ の数値ノイズ床が生じ、ランク判定が不安定になる問題を確認した。
- [`experiments/bidirectional_compiler/src/identifiability.rs`](../../experiments/bidirectional_compiler/src/identifiability.rs) では、外部 BLAS 依存ゼロで $J$ の列空間に直接適用する **One-Sided Jacobi SVD** を実装し、$\sim 10^{-15}$ 精度の特異値分解によって Python（NumPy LAPACK SVD）と **1 ビットのズレもなく完全一致するランク判定**を実現した。

### 5.2 普遍的連続反例（Lean 4 `CE18`）と深さ掃引実測（R2）

以下の 2 つの $1 \to 2 \to 2 \to 1$ ネットワーク（どちらもパラメータ数 $P=13$、自明スケール自由度 $H=4$、期待最大次元 $9$、$[-4, 4]$ 上で Dead ユニット数 **$0$**）を考える：

$$f_A(x) = \operatorname{ReLU}(\operatorname{ReLU}(x + 1) + 2) - \operatorname{ReLU}(\operatorname{ReLU}(-x - 1) + 2)$$
$$f_B(x) = \operatorname{ReLU}(\operatorname{ReLU}(x - 3) + 5) - \operatorname{ReLU}(\operatorname{ReLU}(-x + 3) + 1)$$

- **Lean 4 普遍反例 `CE18`（`deep_relu_hidden_symmetry_counterexample`）**: 任意の非自明順序体 $F$（$\mathbb{R}, \mathbb{Q}$ を含む）の **すべての点 $x \in F$** について $f_A(x) = f_B(x) = x + 1$ が厳密成立するにもかかわらず、第 0 層ニューロン $(1, 1)$ は $f_B$ の第 0 層ニューロン $(1, -3)$・$(-1, 3)$ のいずれとも正スケーリング同値になり得ないことを、`sorryAx` ゼロ・公理ゼロ（`[]`）で機械証明した。
- **Rust / Python 監査一致**: 両実装とも `net_a`, `net_b` に対し `expected_max = 9`, `batch_functional_dim = 4`, **`hidden_symmetry_deficit = 5`**（Dead ユニット `0`）を完全一致で検出した。

さらに R2 実験（入力次元 $d=3$、各アーキテクチャ 24 試行、ランダム初期重み）の深さ・幅掃引結果を以下に示す。

| アーキテクチャ（R2） | 隠れ層数 $L$ | 期待最大次元 $P - H$ | 隠れ対称性発生率（24 試行） | 平均欠損次元（Deficit） | 最大欠損次元 | 平均 Dead ユニット数 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `wide_L1_3-4-1` | 1 | 17 | **0.0%** | `0.00` | `0` | `0.00` |
| `wide_L2_3-4-4-1` | 2 | 33 | **58.3%** | `2.33` | `7` | `0.29` |
| `wide_L3_3-4-4-4-1` | 3 | 49 | **100.0%** | `8.29` | `20` | `0.75` |
| `wide_L4_3-4-4-4-4-1` | 4 | 65 | **100.0%** | `14.00` | `34` | `1.58` |
| `bottleneck_L1_3-2-1` | 1 | 9 | **0.0%** | `0.00` | `0` | `0.00` |
| `bottleneck_L2_3-2-2-1` | 2 | 13 | **50.0%** | `1.58` | `12` | `0.29` |
| `bottleneck_L3_3-2-2-2-1` | 3 | 17 | **100.0%** | `5.38` | `16` | `0.83` |

**結論（`OPEN-5` に対する実務的帰結）**: $L = 1$ では正スケーリング商により 100% 識別可能だが、$L \ge 2$ では Dead ユニットが無くとも隠れ対称性が急増し、$L \ge 3$ では 100% の試行で重み空間の一意性が崩れる。したがって、深層双方向コンパイラの等価性検証は「重みの構文一致」ではなく、**第 4 節の連続領域差分検証（SISM Zonotope）や因果抽象（B4）といった関数・因果レベルの認証を中核に据えるべき**である。

---

## 6. 実験 R3：AlphaEdit 零空間射影 vs ROME vs Nerune Read-Only スロット

モデル編集の最新主力手法である **AlphaEdit**（Fang et al., ICLR 2025 Oral）は、保存すべき既知キー行列 $K_0$ の零空間射影 $P = I - K_0 K_0^+$ を用いることで、逐次編集時の既存知識破壊を防ぐ（Lean 4 定理 **`T91`（`alphaedit_nullspace_exact_preservation`）** として任意回数 $T$ の逐次更新に対する厳密保存を機械証明済み）。

では、AlphaEdit と Nerune の Read-Only 追加スロット方式はどこで性質が分岐するのか？ 次元 $d = 32$ 上で 8 回の逐次編集を行い、既知保存集合 $K_0$ のランク $n_0 \in \{8, 16, 28, 32\}$ を掃引した結果（[`observations_research_bidir_audit.json`](../../experiments/model_semantic_ir/observations_research_bidir_audit.json)）を比較する。

| $n_0 / d$（零空間次元） | 手法 | 適用成功数 | 編集保持 Max Err | 既知保存 $K_0$ Max Err | **未見直交 OOD Max Err** | ベース重み変更 |
| --- | --- | :---: | ---: | ---: | ---: | :---: |
| **`8 / 32`**（null dim 24） | ROME（無制約） | 8/8 | `1.224` | `2.080` | `2.313` | あり |
| | AlphaEdit（固定 $K_0$ 零空間） | 8/8 | `1.483` | `9.16e-16` | `2.064` | あり |
| | AlphaEdit（拡張零空間） | 8/8 | `3.77e-15` | `4.34e-15` | **`2.550`** | あり |
| | **Nerune Read-Only スロット** | **8/8** | **`7.11e-15`** | **`0.0`** | **`0.0`** | **なし** |
| **`16 / 32`**（null dim 16） | AlphaEdit（拡張零空間） | 8/8 | `3.55e-15` | `1.90e-15` | **`2.440`** | あり |
| | **Nerune Read-Only スロット** | **8/8** | **`4.00e-15`** | **`0.0`** | **`0.0`** | **なし** |
| **`28 / 32`**（null dim 4） | AlphaEdit（拡張零空間） | **4/8（容量崖）** | **`3.760`** | `2.98e-15` | **`4.035`** | あり |
| | **Nerune Read-Only スロット** | **8/8** | **`3.55e-15`** | **`0.0`** | **`0.0`** | **なし** |
| **`32 / 32`**（null dim 0） | AlphaEdit（拡張零空間） | **0/8（編集不能）** | **`3.074`** | `0.0` | `0.0` | あり |
| | **Nerune Read-Only スロット** | **8/8** | **`1.78e-15`** | **`0.0`** | **`0.0`** | **なし** |

この比較から、両者の**明確な相補的境界**が浮かび上がる：

1. **未見直交 OOD への漏洩（Lean 4 反例 `CE19`）**: AlphaEdit は既知の $K_0$ 上では厳密に $0$ 誤差だが、線形行列 $\Delta W$ をベース重みへ直接加算するため、$K_0$ にも編集キーにも含まれない未見の直交 OOD キー（$\Delta W \cdot e_{\text{ood}} \ne 0$）には大きな漏洩（`2.06〜4.03`）が生じる。一方、Nerune Read-Only スロットは非線形ゲート（$\operatorname{ReLU}$ / 飽和ランプ）と独立チャネルを用いるため、トリガ不成立領域では $K_0$ も未見 OOD も厳密 `0.0` である。
2. **零空間容量崖**: $\operatorname{rank}(K_0) + T > d$ に達すると AlphaEdit は解空間を失う（$n_0=28$ で 4/8 件、$n_0=32$ で 0/8 件）。Nerune はベース重みを不変のままスロット数に応じた線形メモリ増加（$+O(T d)$）と引き換えに、任意個数の非干渉編集と即座のロールバック（Deallocate, `T65`）を可能にする。
3. **トレードオフ（正直な限界）**: AlphaEdit は追加パラメータゼロ・推論計算量ゼロ増でモデル重み形状を完全に維持できる利点がある。一方、Nerune Read-Only スロットは僅かな追加スロット（例：3B/7B モデルで `+0.04%`）とゲート誤発火設計（言い換え耐性 vs Hard Negative のトレードオフ）を必要とする。

---

## 7. Luve と Paletta による Cerune プログラム開発と 6 経路暗号検証

Cerune エコシステム内で双方向検証自体をネイティブ実行できるよう、**Luve**（Cerune 公式ドキュメント MCP サーバ `Luve v0.2.0` で `array_copy` / `f64` / `run-image` 仕様を参照）と **Paletta**（Cerune 6 経路暗号検証ハーネス）を用いて 2 層の Cerune プログラムを構築・検証した。

### 7.1 Cerune ネイティブ差分検証ライブラリと 4 経路 CI 統合

- [`src/diff_verify.ceru`](../../src/diff_verify.ceru): `mlp::MLPModel` を直接受け取り、Naive IBP・Coupled Differential IBP・Theorem T8 `f64` 安全マージン判定・VeryDiff Margin Top-1 認証を実行する純 Cerune モジュール。
- [`examples/bidir_differential_verify.ceru`](../../examples/bidir_differential_verify.ceru): 6 種の検証ケース（D1〜D6）を実行し、`ALL_NERUNE_DIFF_VERIFY_OK: true` を出力。[`scripts/verify_ci.py`](../../scripts/verify_ci.py) に登録し、Cerune 4 経路（`run`, `run-mir`, `run-mir --ssa`, `run-vm`）でバイト完全一致を確認した。

### 7.2 Paletta 6 経路暗号検証・リプレイ（`saved-ir` / `saved-vm` を含む）

Paletta は厳格な権限ハッシュ（`--permissions-sha256 b72d5af0dc002244b0ccc4669ecf070c690d8fe90e9cd2b3a8287b89b9879c40`）と Windows Job Object によるプロセス隔離のもと、`hir` / `mir` / `ssa` / `vm` に加えて **シリアライズ済みバイナリイメージ実行（`saved-ir` / `saved-vm`）** を含む全 6 経路を暗号ハッシュ付きで照合・記録（`paletta-record-v2`）する。

- 自己完結型プログラム [`examples/paletta/program.ceru`](../../examples/paletta/program.ceru)（3,378 バイト、`import` ゼロ、Cerune 128 KiB イメージ上限に対し `build ir` = 38.8 KiB / `build vm` = 46.2 KiB）と検証計画 [`examples/paletta/plan.json`](../../examples/paletta/plan.json) を作成。
- Paletta `verify` および `replay` を実行し、[`examples/paletta/program.record.json`](../../examples/paletta/program.record.json) に凍結した証跡：
  - `source_sha256`: `7a58bc2dd0224582eb8923748a4a2fe902e5487077585500d0f5288c79b76816`
  - `plan_sha256`: `7841b662fda14ca621efdefbf90337976981b2d70d0a364be12a4fb851d2c32b`
  - **全 6 経路**（`hir`, `mir`, `ssa`, `vm`, `saved-ir`, `saved-vm`）：すべて `stdout_bytes: 63`, `exit: 0`, `status: "matched"`, **`agreement: true, passed: true`**。
- 詳細な再現手順は [`examples/paletta/README.md`](../../examples/paletta/README.md) にまとめた。

---

## 7.5 Looped / Recurrent-Depth Transformer と Verified-iWSP（実験 R5）

2025〜2026 年の主要アーキテクチャ潮流である **Looped Transformer**（Huginn `2502.05171`、Ouro `2510.25741`、LoopFormer `2602.11451`、DeepLoop `2607.13491`、Jacobian Lens `2609.01924`）と、勾配降下法を使わずコードで重みを書く **iWSP**（Mehta et al. `2611.18114`）は、Nerune の双方向コンパイラ・連続領域検証と構造的に高い親和性を持つ。

- **有界 Cerune `while` ループ ⇄ `LoopedModel` 双方向コンパイル**（[`looped_transformer.rs`](../../experiments/bidirectional_compiler/src/looped_transformer.rs)）：既存の `hir_to_ir.rs` が一般ループを `F2` で拒否する安全契約を保ったまま、静的上限付き反復 `while t < R { h = step(h, x); t = t + 1; }` を **Prelude → 共有ブロック×$R$（入力注入あり）→ Coda** へ解析変換し、再コンパイル可能な Cerune `while` ループソースを復元する（非有界ループは引き続き `F2` で拒否）。
- **$r$ ステップ連続領域差分検証と Banach 縮小均一上界（`T96`〜`T99`）**：R5a（収縮的 `SiLU` Looped Transformer、`L_step = 0.1500`）では、$r = 1..16$ の全深さで Coupled Loop Diff-IBP が **`1.40e-4`**（Naive IBP `0.1474` 比 **`1,055×` タイト**）を維持し、Lean 4 定理 `T97` が与える全深さ均一上界 **`4.09e-4`** の内側に厳密収束した。
- **DeepLoop 残差スケーリング安定性（`CE21`）**：R5b（$r = 32$）において、無スケール残差（$\alpha = 1.0$）が **$2^{32} = 4.29 \times 10^9$** へ指数発散するのに対し、DeepLoop スケーリング（$\beta = (8r)^{-1/2}$）は **`6.96`**、平均化 $1/r$ は **`2.68`（$< e$）** に留まった。
- **動的 Exit Gate（Ouro / LoopFormer）**：R5c（$\eta = 10^{-5}$）では最大 16 ステップに対し平均 **`4.88` ステップ（最大 `5`、3.28× 短縮）** で早期停止し、全 16 ステップとの出力差は **`3.08e-7`** 以下だった（`T99` で誤差上界を普遍証明）。
- **Verified-iWSP（CEGIS 型反例フィードバック、`CE22`）**：iWSP（`2611.18114`）の LLM 監査依存ループを強化し、Cerune 候補プログラムを連続領域差分検証へ接続して具体反例（`CounterexampleWitness`）を返すハーネスを実装。有限格子 `{-1, 0, 1}` で誤差 `0.0` を通過してしまう過適合候補が、連続内点 `x = 0.5` の証人（誤差 `1.0`）で確実に反証されることを Lean 4（`CE22`）と R5d の両方で固定した。
- **Cerune ネイティブ 4 経路検証**：[`src/nn/looped.ceru`](../../src/nn/looped.ceru) および [`examples/looped_transformer.ceru`](../../examples/looped_transformer.ceru)（`L1`〜`L5`）を [`scripts/verify_ci.py`](../../scripts/verify_ci.py) へ登録し、全 4 経路バイト一致を確認済み。

| 実験 R5 指標 | 実測結果 | 根拠・対応定理 |
| --- | --- | --- |
| **R5a: `SiLU` Looped（$r=16$, $10^{-3}$ 摂動）** | Coupled **`1.40e-4`** vs Naive `0.1474`（**`1,055×`**） / 均一上界 **`4.09e-4`** | `T96`, `T97`, `T98` |
| **R5b: DeepLoop 残差スケール（$r=32$）** | $\alpha=1.0$: `4.29e9` vs $\beta=(8r)^{-1/2}$: **`6.96`** vs $1/r$: **`2.68`** | `CE21` |
| **R5c: 動的 Exit Gate（$\eta=10^{-5}$ / 最大 16）** | 平均 **`4.88` ステップ**（最大 `5`）、最大誤差 **`3.08e-7`** | `T99` |
| **R5d: Verified-iWSP（有限格子 vs 連続反証）** | 格子 `{-1,0,1}`: `0.0`（誤合格） / 内点 `0.5`: **`1.0`（反証）** | `CE22` |

---

## 8. Lean 4 形式検証の拡張（`T86`〜`T100`・`CE17`〜`CE22`、全 126/126 宣言）

[`BidirectionalDiffVerify.lean`](../../experiments/formal_verification/NeruneVerify/BidirectionalDiffVerify.lean)・[`SmoothDiffVerify.lean`](../../experiments/formal_verification/NeruneVerify/SmoothDiffVerify.lean)・[`LoopedTransformer.lean`](../../experiments/formal_verification/NeruneVerify/LoopedTransformer.lean) を備え、Mathlib 非依存・任意の抽象順序体 `[LinearOrderedField F]`（$\mathbb{R}, \mathbb{Q}$ を包含）上で以下の 21 命題を機械証明した。[`run_audit.py`](../../experiments/formal_verification/run_audit.py) による全件公理監査で **`126/126` 宣言が合格、`sorryAx` ゼロ・独自公理ゼロ** を確認している。

| ID | 宣言名 | 依存公理 | 証明内容（対応する実装・研究） |
| :---: | --- | :---: | --- |
| **T86** | `arbitrary_depth_skip_passthrough_exact` | `[]`（純構成的） | 任意深さ $k$ の ReLU パススルーとスキップ対恒等式（`deep_model.rs`） |
| **T87** | `diff_ibp_relu_sound` | `[]` | Coupled Differential IBP の 4 場合普遍健全性＋Dead/Active 厳密化（ReluDiff, `diff_verify.rs`） |
| **T88** | `sism_scaled_relu_residual_sound` | `[propext]` | SISM 残差吸収不等式 $|\operatorname{ReLU}(s z + r) - s\operatorname{ReLU}(z)| \le |r|$（`diff_verify.rs`） |
| **T89** | `margin_certified_top1_equivalence` | `[]` | VeryDiff Margin-Certified Top-1 等価性（TACAS 2025, `diff_verify.rs`） |
| **T90** | `tropical_max_affine_relu_decomp` | `[]` | トロピカル分解 $\max(a,b) = b + \operatorname{ReLU}(a-b)$・$\min$ 双対（Zhang et al. 2018） |
| **T91** | `alphaedit_nullspace_exact_preservation` | `[Quot.sound]` | 任意回数 $T$ の零空間射影逐次更新による $K_0$ 厳密保存（AlphaEdit, ICLR 2025） |
| **T92** | `mvt_coupled_smooth_diff_ibp_sound` | `[]` | 4 隅閉区間乗算による MVT 滑らか活性化 Coupled Diff-IBP 普遍健全性（`smooth_diff_verify.rs`） |
| **T93** | `mvt_centered_linear_diff_zonotope_sound` | `[propext]` | 2 次タイトな中央勾配 Smooth Diff-Zonotope 誤差上界（`smooth_diff_verify.rs`） |
| **T94** | `readonly_swiglu_overlay_exact_cancellation_and_bound` | `[]` | Read-Only `SwiGLU` 残差オーバーレイのベース FFN 厳密相殺＋双線形区間包囲（`smooth_diff_verify.rs`） |
| **T95** | `homogeneous_swiglu_norm_spike_tail_contraction` | `[Quot.sound]` | 無バイアス斉次 `SwiGLU` ゲートのノルムスパイク（$\kappa \ge 1$）負裾収縮定理 |
| **T96** | `looped_perturbation_geometric_bound` | `[]` | 任意深さ $r$ の Looped Transformer 摂動等比上界 $L^r d_0 + \delta \sum_{k=0}^{r-1} L^k$ |
| **T97** | `looped_contraction_uniform_bound` | `[]` | Banach 縮小（$0 \le L \le 1$）下での全深さ均一安定上界 $(1-L) d_r \le \delta$ |
| **T98** | `looped_residual_step_lipschitz_sound` | `[propext]` | 残差ループブロック $T(h) = h + \alpha f(h)$ の 1 ステップ Lipschitz 上界 $1 + \alpha K$ |
| **T99** | `looped_exit_gate_error_bound` | `[propext]` | Ouro / LoopFormer 動的 Exit Gate 早期停止後の全将来ステップ誤差上界 |
| **T100** | `looped_input_injection_exact_preservation` | `[]` | Huginn 型入力注入付き重み共有ループの全深さ厳密保存帰納法 |
| **CE17** | `naive_independent_ibp_wrapping_counterexample` | `[]` | 同一 ReLU 関数上で Naive IBP が非ゼロ上界 `1 ≠ 0` を返すラッピング効果反例 |
| **CE18** | `deep_relu_hidden_symmetry_counterexample` | `[]` | 任意の非自明順序体 $F$ 上で普遍一致（$x+1$）かつ L0 置換・スケール非同値な $L=2$ 対（`OPEN-5`） |
| **CE19** | `nullspace_ood_leakage_counterexample` | `[]` | $K_0 = \{e_0\}$ を厳密保存する零空間更新が未見直交 OOD キー $e_1$ へ `1 ≠ 0` 漏洩する反例 |
| **CE20** | `relu_unit_slope_unsound_for_smooth_activations_counterexample` | `[]` | ReLU の `[0, 1]` 勾配仮定が `tanh-GELU`（`4504 > 4000`）・`SiLU`（`4397 > 4000`）で過小評価となる反例 |
| **CE21** | `looped_unscaled_residual_exponential_blowup_counterexample` | `[]` | 無スケール残差ループ $\alpha=1$ の指数発散（`16`）vs DeepLoop スケール $\alpha=1/4$（`625/256 < 3`） |
| **CE22** | `iwsp_finite_grid_overfit_continuous_refutation_counterexample` | `[]` | 有限格子 `{-1, 0, 1}` で 100% 一致する iWSP 候補が内点 `x=1/2` で破綻（`1 ≠ 0`）する反例 |

---

## 9. 限界と未解決の証明義務（`OPEN-1`〜`OPEN-6`）

今回の拡張で多くの実用的・理論的ギャップを埋めた一方、以下は**依然として未解決（証明済みと主張しない）**であり、[`observations_formal_v0.json`](../../experiments/formal_verification/observations_formal_v0.json) で明示的に追跡している。

- **`OPEN-1`（実 Cerune HIR 操作的意味論との結合）**: Lean 4 で証明したのは抽象代数層（`T1`, `T4`, `T86` 等）であり、`cerune-lang` のパーサ・型検査器・HIR 実行器そのものの形式化は未接続。
- **`OPEN-2`（滑らか活性化の Mathlib 超越関数実体化）**: `Softplus` / `SiLU` / `tanh-GELU` の導関数・極値 $z^*$ は条件付き定理（`T12`〜`T14`）であり、Mathlib `Real.exp` / `HasDerivAt` による具体証明は未実施。
- **`OPEN-3`（IEEE-754 `binary64` 厳密ビット丸め証明）**: `T8` により抽象丸め余裕 $\delta$ の十分性は証明済みで、`diff_verify.rs` と `deep_model.rs` に実装済みだが、Quantelia の `matvec_affine_f64` や多項式超越関数そのものの FloatLib `Binary 11 52` 機械証明は残課題。
- **`OPEN-4`（Cerune 全経路の普遍浮動小数点等価性）**: 18 サンプル×4 経路および Paletta 6 経路でバイト一致を実測したが、任意の `f64` プログラムに対する普遍的コンパイラ等価性証明は Cerune 側課題。
- **`OPEN-5`（$L \ge 2$ 一般逆抽出の標準形）**: 本研究の `CE18` と R2 により、隠れ対称性の存在と深さ依存の欠損率を明確化したが、一般のトロピカル多面体に対する決定可能な標準形アルゴリズムは未解決。
- **`OPEN-6`（ホスト言語 UTF-8 / BPE 精錬）**: 抽象 Tokenizer 契約（`T50`〜`T53`）と Python / Rust / Cerune 実装の機械的精錬証明は未接続。

---

## 10. 再現コマンド一覧

```powershell
# 1. Rust 双方向コンパイラ・連続領域差分検証・識別可能性監査テスト（Release 推奨）
cargo test --release --manifest-path experiments/bidirectional_compiler/Cargo.toml

# 2. 新規 CLI サブコマンド実行例（compile-deep / diff-verify / identifiability）
cargo run --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- compile-deep --input <file.ceru> --fn <f1[,f2,...]> --out-neir <out.neir> --out-source <recon.ceru>
cargo run --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- diff-verify --lhs <a.neir> --rhs <b.neir> --mode zonotope --radius 1.0 --eps 1e-6
cargo run --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- identifiability <file.neir> --radius 1.0 --probes 64

# 3. Python 研究検証スイート（R1 / R2 / R3）および全ユニットテスト
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_research_bidir_audit.py
experiments/model_semantic_ir/.venv/Scripts/python.exe -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v

# 4. Cerune 4 経路 CI 検証・リンクチェック・Quantelia 同期確認
experiments/model_semantic_ir/.venv/Scripts/python.exe scripts/verify_ci.py --links
experiments/model_semantic_ir/.venv/Scripts/python.exe scripts/sync_quantelia.py --check
experiments/model_semantic_ir/.venv/Scripts/python.exe scripts/verify_ci.py --cerune <PATH_TO_CERUNE_EXE>

# 5. Lean 4.36.0 全 114 宣言ビルド＆公理監査（0 sorryAx / 0 custom axioms）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/formal_verification/run_audit.py
```
