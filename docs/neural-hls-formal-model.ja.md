# Neural HLS 形式モデル（Formal Model）

本ドキュメントは、[Bidirectional Neural HLS](neural-hls.ja.md) における **合成（Synthesis）・逆合成（Reverse Synthesis）・部分再合成（Partial Re-Synthesis）・意味的等価性（Semantic Equivalence）・資源制約（Resource Constraints）** を数学的に定式化し、既存の [NEIR 正式意味論仕様書](neir-formal-semantics.ja.md)、[Semantics 階層・双方向分類](semantics-and-bidirectionality-taxonomy.ja.md)、および Lean 4 証明群（`NeruneVerify`, 40 定理 + 12 反例）と対応付ける。

---

## 1. 空間と写像の基本定義

次の 4 つの対象空間を定義する：

- $\mathcal{H}$：高位仕様・人間可読アルゴリズム空間（Cerune Source / HIR / S2 アルゴリズム仕様）
- $\mathcal{I} = \mathcal{I}_{\text{S0}} \cup \mathcal{I}_{\text{S1}} \cup \mathcal{I}_{\text{S2}}$：Model Semantic IR / NEIR 空間（実行・幾何/回路・因果の 3 階層）
- $\mathcal{N}$：ニューラルネットワークパラメータ空間（MLP / Transformer / VAE / GAN / Diffusion）
- $\mathcal{R}$：資源予算空間（静的メモリ上限 `memory_budget_bytes`、隠れ幅・層数、予約デッドレーン数、精度 `f64`、乱数シード）

それぞれの評価意味論を $\llbracket \cdot \rrbracket_D : (\mathcal{H} \cup \mathcal{I} \cup \mathcal{N}) \to (D \to Y)$（定義域 $D = [-R, R]^d$ 上の写像、外側は常に `unknown`）と書く。

---

## 2. Neural HLS の 4 つの基本演算

### 2.1 合成（Synthesis / Lowering）
$$
\mathrm{Synth} : \mathcal{I} \times \mathcal{R} \rightharpoonup \mathcal{N} \cup \{\bot_{\text{diag}}\}
$$
与えられた IR $S \in \mathcal{I}$ と資源予算 $r \in \mathcal{R}$ に対し、資源制約 $\mathrm{Cost}(M) \le r$ を満たすモデル $M = \mathrm{Synth}(S, r)$ を生成するか、実現不能な場合は暗黙近似せず明示診断 $\bot_{\text{diag}}$ で拒否する。

- **健全性（Soundness）**:
  - 厳密領域（`cpwl_1layer`, Theorem **T1**）：$\forall x \in F^d,\; \llbracket M \rrbracket_F(x) = \llbracket S \rrbracket_F(x)$
  - 誤差上界領域（`smooth_hybrid`, Theorem **T13–T14**）：$\forall x \in D,\; |\llbracket M \rrbracket(x) - \llbracket S \rrbracket(x)| \le \varepsilon(S, r)$

### 2.2 逆合成（Reverse Synthesis / Extraction）
$$
\mathrm{RevSynth} : \mathcal{N} \times D \rightharpoonup \mathcal{I} \cup \{\bot_{\text{diag}}\}
$$
ニューラルネットワーク $M \in \mathcal{N}$ から、対称群 $G$（置換 $S_H$・正スケーリング $\mathbb{R}_+^*$・Attention $GL(d)$・潜在 $O(d_z)$）による冗長性を商空間 $\mathcal{N} / G$ で吸収しつつ、意味構造 $S \in \mathcal{I}$ を抽出する。

- **対称性不変性（Symmetry Invariance）**: $\forall g \in G,\; \mathrm{RevSynth}(g \cdot M, D) \equiv \mathrm{RevSynth}(M, D)$（Theorem **T2, T15–T16, T18, T21**）
- **理論的上限**: 生重み $M$ の一意復元は $G$ の存在により数学的に不可能であり、再現可能な上限は商空間 $M / G$（S1）または因果整合クラス（S2）である。

### 2.3 部分再合成（Partial Re-Synthesis / Edit Write-Back）
$$
\mathrm{Patch} : \mathcal{N} \times \Delta\mathcal{I} \times \mathcal{R} \rightharpoonup \mathcal{N} \cup \{\bot_{\text{diag}}\}
$$
モデル $M_0$ 全体を再合成・再学習せず、IR 差分 $\Delta S$ のみを既存重みへ反映して $M_1$ を得る。編集前に定義域 $D$ を $(E, I, B)$ へ事前凍結分割し、以下を検証する：

$$
\forall x \in I,\; |\llbracket M_1 \rrbracket(x) - \llbracket M_0 \rrbracket(x)| \le \delta_I
\qquad\land\qquad
\forall x \in E,\; |\llbracket M_1 \rrbracket(x) - \llbracket S_1 \rrbracket(x)| \le \delta_E
$$

- ReLU 直接パッチ・T8 認証デッドレーン割当て（Theorem **T8–T11, T17, T26, T32, T34**）：$\delta_I = 0$（厳密ゼロリーク）
- 滑らか活性化（Theorem **T13–T14**）：明示誤差上界 $\delta_I, \delta_E$ を保証
- 構造的限界：**CE4/CE5/CE10**（LayerNorm 上流の座標結合）、**CE6**（非因果 Attention）、**CE11**（中間層編集の下流因果波及）

### 2.4 意味的等価性検証（Semantic Equivalence Checking）
2 つのモデル $M_A, M_B \in \mathcal{N}$（例：合成モデルと学習モデル）の等価性は、双方向性 B1–B4 に対応して 3 段階で定義される：

1. **機能等価（Functional Equivalence, S0/B2）**:
   $$\forall x \in D,\; |\llbracket M_A \rrbracket(x) - \llbracket M_B \rrbracket(x)| \le \varepsilon_{\text{fn}}$$
2. **回路・幾何等価（Circuit Equivalence, S1/B2）**:
   $$\mathrm{RevSynth}_{\text{S1}}(M_A, D) =_{\mathcal{I}/G} \mathrm{RevSynth}_{\text{S1}}(M_B, D)$$
3. **因果介入等価（Causal Abstraction Equivalence, S2/B4, Geiger et al. 2024/2025）**:
   共通の高位アルゴリズム $H \in \mathcal{H}$ と整合写像 $\tau_A, \tau_B$（回転直交部分空間射影 $P = U U^\top$ を含む）が存在し、可換図式（Theorem **T35–T36**）
   $$\llbracket M \rrbracket(\mathrm{do}_P(b, s)) = \llbracket H \rrbracket(\mathrm{do}_H(\tau(b), \tau(s)))$$
   を満たす。訓練データ上の入出力一致だけでは不十分であり（**CE12**）、反事実的交換介入一致率（IIA）と非ターゲット補空間保存（$Q(\mathrm{do}_P(b, s)) = Q(b)$）の両立を要求する。

---

## 3. 資源制約モデル（Resource Model）

Neural HLS における資源制約 $r \in \mathcal{R}$ は以下を明示契約として扱う：

1. **静的メモリ予算**: `memory_budget_bytes` $\ge 8 \sum_v \prod \mathrm{shape}(v)$（超過時は静的拒否）
2. **予約デッドレーン容量**: Theorem **T8** 安全マージン $R\|w\|_1 + b \le -\delta$ で認証された再利用可能ユニット数（枯渇時は明示拒否）
3. **精度・決定性契約**: IEEE-754 `f64` 固定（暗黙の `f32`/`bf16` 降格禁止）、`bias_first_left_fold`、明示シード PRNG
4. **未証明義務の隔離**: 実 HIR 意味論接続（`OPEN-1`）・Mathlib 超越関数（`OPEN-2`）・`FloatLib Binary 11 52`（`OPEN-3`）・Cerune 4 経路普遍等価性（`OPEN-4`）・$L \ge 2$ 標準形（`OPEN-5`）は契約外として明示分離する。
