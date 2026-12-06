# Nerune IR（NEIR）正式意味論仕様書（Formal Semantics）

本仕様書は、Nerune IR（`nerune-neir-v1` / `nerune-neir-v2`）の **構文・静的型／形状規則・Big-Step 評価意味論・契約意味論（編集・メモリ・乱数・保証）・拒否規則** を厳密に定義し、実装（Cerune / Rust / Python）および Lean 4 形式検証（`NeruneVerify`）と 1 対 1 で対応付けるための正式文書である。

> [!IMPORTANT]
> 本仕様書は **「理想的な順序体 $F$（実数 $\mathbb{R}$ を含む）上の代数的意味論」** と **「IEEE-754 `binary64`（`f64`）決定的実行意味論」** を明示的に分離する。両者の差分は未証明義務 `OPEN-3` として管理し、暗黙に同一視しない。

---

## 1. 抽象構文（Abstract Syntax）

NEIR 文書 $P$ は次の 8 組で構成される：

$$
P ::= \langle \text{schema},\; \text{ir\_kind},\; \Sigma,\; D,\; S,\; B,\; G,\; \Pi \rangle
$$

- $\Sigma = (\text{name}, d_{\text{in}}, d_{\text{out}})$：関数シグネチャ
- $D = (\text{l\_inf\_box}, d_{\text{in}}, R, \text{outside\_status})$：定義域契約（$x \in [-R, R]^{d_{\text{in}}}$、外側は常に `unknown`）
- $S = (\text{precision}, \text{real\_vs\_float}, \text{accumulation\_order}, \varepsilon_{\text{approx}})$：数値意味論契約
- $B$：計算本体（`ir_kind` により 5 種のうち 1 種）
  1. `cpwl_1layer`（v1）：1 隠れ層 ReLU 区分線形表現（アフィン基底＋ヒンジ集合）
  2. `cpwl_multi_output`（v2）：多出力 1 隠れ層 ReLU 表現
  3. `cpwl_deep_dag`（v2）：残差加算・連結を含む多層 ReLU DAG
  4. `smooth_hybrid`（v2）：Softplus / SiLU / tanh-GELU 等の滑らか活性化＋誤差上界
  5. `tensor_graph`（v2）：静的形状・メモリ予算・明示乱数シード付き多次元テンソル DAG
- $G = (\text{claimed\_level}, \text{domain\_scope}, \text{outside\_domain\_guarantee}, \text{formal\_proof\_status}, \text{open\_obligations})$：保証契約
- $\Pi$：出自（provenance）と SHA-256 内容ダイジェスト

---

## 2. 静的型・形状・健全性規則（Static Typing & Well-Formedness）

Verifier $\vdash_{\text{wf}} P$ は、評価前に以下を **すべて静的に** 検証し、1 つでも違反すれば実行を拒否する（暗黙近似・暗黙ブロードキャスト禁止）：

1. **数値衛生（Numeric Hygiene）**: すべての定数・重み・バイアス・半径は有限 `f64` であり、`NaN`・`±Inf`・`-0.0` を禁止する。
2. **DAG 非巡回性**: `cpwl_deep_dag` および `tensor_graph` のノード列はトポロジカル順に定義され、参照先ノードは必ず先行定義済みでなければならない（循環参照は静的拒否）。
3. **静的形状規則（`tensor_graph`）**: 各ノード $v$ は明示的な静的形状 $\text{shape}(v) = [s_0, \dots, s_{k-1}]$（すべて $s_i \ge 1$）を持ち、以下を満たす：
   - `Input`: $\prod s_i = d_{\text{in}}$
   - `Constant(vals)`: $|\text{vals}| = \prod s_i$
   - `MatMul(A, B)`: $\text{shape}(A) = [M, K],\; \text{shape}(B) = [K, N] \implies \text{shape} = [M, N]$
   - `Add(A, B)` / `Mul(A, B)`: $\text{shape}(A) = \text{shape}(B)$
   - `Scale(A, c)` / `Activation(A)` / `LayerNorm(A, \varepsilon)` / `RMSNorm(A, \varepsilon)` / `RowSoftmax(A)`: 入力形状を保存（$\varepsilon > 0$ 必須）
   - `ScaledDotProductAttention(Q, K, V)` / `CausalScaledDotProductAttention(Q, K, V)`:
     $Q:[T_q, d_k],\; K:[T_k, d_k],\; V:[T_k, d_v] \implies \text{shape} = [T_q, d_v]$（因果版は $T_q = T_k$）
   - `GaussianNoise(seed, \mu, \sigma)`: $\sigma \ge 0$、明示整数シード `seed` 必須
4. **静的メモリ予算契約（`memory_budget_bytes`）**:
   $$\text{TotalBytes}(B) = 8 \sum_{v \in \text{nodes}(B)} \prod_{s \in \text{shape}(v)} s \;\le\; \text{memory\_budget\_bytes}$$
   超過時は実行前に静的拒否する。
5. **過剰主張拒否（Anti-Overclaim Rule）**:
   - `smooth_hybrid` または `Attention` / `LayerNorm` / `RMSNorm` / `RowSoftmax` / `GaussianNoise` / `Exp` / `Sigmoid` を含む `tensor_graph` に対し、`claimed_level = "analytic_exact"` を主張する文書は **静的拒否** する。
   - `content_digest_sha256` が正規化テキストの SHA-256 と一致しない文書は **静的拒否** する。

---

## 3. Big-Step 評価意味論（Operational & Denotational Semantics）

### 3.1 理想順序体意味論（$\llbracket P \rrbracket_F$）
任意の線型順序体 `[LinearOrderedField F]` 上での数学的意味論（Lean 4 定理群の対象）：

- **`cpwl_1layer`**:
  $$\llbracket P \rrbracket_F(x) = a \cdot x + b_0 + \sum_{k} s_k \cdot \max(0,\; n_k \cdot x + c_k)$$
- **Pre-Norm Attention / QK・OV 回路**:
  $$\text{Scores}(X) = \frac{(X W_Q)(X W_K)^\top}{\sqrt{d_k}} = \frac{X (W_Q W_K^\top) X^\top}{\sqrt{d_k}}, \quad \text{Out}(X) = \text{Attn}(X) (W_V W_O)$$
- **Causal Masking（厳密下三角）**: 位置 $i$ は $j \le i$ のみを参照し、$j > i$ の重みは $-10^9$ 等の近似ではなく **構造的に $0$**。
- **DDPM / DDIM ($\eta=0$)**:
  $$x_t = s_t x_0 + \sigma_t \varepsilon, \quad \hat{x}_0 = \frac{x_t - \sigma_t \hat{\varepsilon}}{s_t}, \quad x_{\text{prev}} = s_{\text{prev}} \hat{x}_0 + \sigma_{\text{prev}} \hat{\varepsilon}$$

### 3.2 IEEE-754 `binary64` 決定的実行意味論（$\llbracket P \rrbracket_{\text{f64}}$）
Cerune 4 経路・Rust NEIR 評価器・Python `neir_io.py` が共有する決定的評価契約：

- **精度**: 全演算を IEEE-754 `binary64`（`f64`）で実行し、暗黙の `f32` / `bf16` 降格を禁止する。
- **演算順序**: 内積・アフィン層は `bias_first_left_fold`（`(((b + w_0 x_0) + w_1 x_1) + ...)`）で左畳み込みする。
- **乱数意味論**: `GaussianNoise(seed, μ, σ)` は Park-Miller LCG（$a=48271, m=2^{31}-1$）＋ Box-Muller 変換により、3 言語間で同一シードから同一標本列を生成する。
- **3 言語パリティ契約**: 同一 NEIR 文書 $P$ に対し、Cerune 4 経路（`run`, `run-mir`, `run-mir --ssa`, `run-vm`）はバイト完全一致し、Rust NEIR 評価器および Python 評価器と $|\llbracket P \rrbracket_{\text{Cerune}} - \llbracket P \rrbracket_{\text{Rust}}| \le 10^{-12}$ を満たす。

---

## 4. 編集契約意味論（Pre-Frozen $(E, I, B)$ Edit Contract）

編集 $\Delta: P_0 \mapsto P_1$ の妥当性は、**重み変更前に** 定義域 $D = [-R, R]^d$ を次の 3 領域へ事前分割して評価する：

- **Effect 領域 $E \subseteq D$**: 編集により出力が規定通り変化すべき入力集合
- **Invariance 領域 $I \subseteq D$**: 編集後も出力が保存されるべき入力集合（厳密編集では $\forall x \in I,\; \llbracket P_1 \rrbracket(x) = \llbracket P_0 \rrbracket(x)$）
- **Boundary 領域 $B \subseteq D$**: 切替超平面近傍 $|n \cdot x + c| < \varepsilon$（別枠観測）
- **OOD 領域 $\mathbb{R}^d \setminus D$**: 契約外（`outside_domain_guarantee = "none_unknown"`、**CE1** により ID dead 認証は OOD へ自動拡張しない）

**Theorem T8 丸め安全マージン規則**:
IEEE-754 `f64` 実装でデッドユニットを認証する際は、ゼロマージン判定 $R\|w\|_1 + b \le 0$（**CE3** で破綻）を禁止し、必ず安全マージン
$$R\|w\|_1 + b \le -\delta, \quad \delta = (d + 2)\,\varepsilon_{\text{f64}}\,\max(R\|w\|_1 + |b|, 1)$$
を要求する。

---

## 5. Lean 4 形式証明・反例・未証明義務の 1 対 1 トレーサビリティ

| 意味論の性質 | Lean 4 定理 / 反例（[AuditAxioms.lean](../../experiments/formal_verification/AuditAxioms.lean)） | 実装対応 | 状態 |
|---|---|---|---|
| `cpwl_1layer` 降下・抽出・正スケーリング・4 状態分類 | `T1`, `T2`, `T3a–d`, `T4` | `ir_to_nn.rs`, `nn_to_ir.rs`, `deep_model.rs` | **証明済** |
| IBP 健全性・深層デッドチェーン・`f64` 安全マージン | `T5`, `T6`, `T7a–b`, `T8` / `CE1`, `CE2`, `CE3` | `deep_model.rs`, `nn_to_ir.rs`, `partial_patch.rs` | **証明済** |
| $(E, I, B)$ 編集契約・ヒンジ削除キャンセル | `T9`, `T10`, `T11` | `partial_patch.rs` | **証明済** |
| 滑らか活性化対称性・$\varepsilon$-準 dead 誤差上界 | `T12`, `T13`, `T14` | `smooth_model.rs` | **証明済**（`SmoothActCert` 条件付） |
| Transformer QK/OV ゲージ・MHA 置換・Causal 遮断 | `T15–T20` / `CE4`, `CE5`, `CE6` | `neir_v2.rs`, `norm_and_attn.ceru` | **証明済** |
| VAE $O(d_z)$ 対称性・崩壊チャネル・KL 非負性 | `T21–T24` / `CE7` | `vae.ceru`, `phase7a_vae_latent.py` | **証明済** |
| GAN 均衡 $D^*=1/2$・合成保存・Dirac-GAN 発散 | `T25–T27` / `CE8` | `gan.ceru`, `phase7b_gan_game.py` | **証明済** |
| DDPM/DDIM 復元・軌道不変・高ノイズ誤差増幅 | `T28–T30` / `CE9` | `diffusion.ceru`, `phase7c_diffusion_ddim.py` | **証明済** |
| 学習済み LM logit シフト不変・多層因果閉包・下流波及 | `T31–T34` / `CE10`, `CE11` | `causal_transformer_lm.ceru`, `multilayer_causal_lm.ceru` | **証明済** |
| 実 Cerune HIR 意味論・Mathlib 超越関数・`FloatLib Binary 11 52`・4 経路普遍等価性・$L \ge 2$ 標準形 | — | `observations_formal_v0.json` に明示記録 | **未証明（`OPEN-1`〜`OPEN-5`）** |
