# 5 モデル横断アーキテクチャ監査レポート（Nerune 89M / GPT-2 Small / Pythia-160M / SmolLM2-135M / Qwen2.5-0.5B）

関連レポート: [研究範囲・実測まとめ](../research-overview.ja.md) | [共通 Model Semantic IR・オーバーレイ手順](../specs/common-model-semantic-ir.ja.md) | [GPT-2 Small 詳細監査](gpt2-small-third-party-audit.ja.md) | [言い換え耐性監査](paraphrase-generalization-audit.ja.md)

本レポートは、独自モデル（Nerune 89M）と 4 系統の第三者公開学習済みモデル（`openai-community/gpt2`, `EleutherAI/pythia-160m`, `HuggingFaceTB/SmolLM2-135M`, `Qwen/Qwen2.5-0.5B`）に対し、元モデルの再学習・既存重みの変更を一切行わない Read-Only 条件で同一プロトコル（Gate 1〜4）を CPU 上で実行し、アーキテクチャを越えて共通化できる性質と、モデル固有に変化する実装制約・失敗境界を整理した記録である。

- 実装・照合・監査スクリプト:
  - 拡張アダプタ（純粋 Python + NumPy、`bf16/f16 -> f32` Read-Only 読込）: [`arch_adapters_ext.py`](../../experiments/model_semantic_ir/arch_adapters_ext.py)
  - Hugging Face `transformers` 標準実装照合: [`verify_ext_reference_parity.py`](../../experiments/model_semantic_ir/verify_ext_reference_parity.py)
  - 横断監査ドライバ: [`run_cross_arch_audit.py`](../../experiments/model_semantic_ir/run_cross_arch_audit.py)
  - 単体テスト: [`test_cross_arch_adapters.py`](../../experiments/model_semantic_ir/test_cross_arch_adapters.py)
- 生観測データ（JSON）:
  - Pythia-160M: [`observations_pythia_160m_parity.json`](../../experiments/model_semantic_ir/observations_pythia_160m_parity.json) / [`observations_pythia_160m_audit.json`](../../experiments/model_semantic_ir/observations_pythia_160m_audit.json)
  - SmolLM2-135M: [`observations_smollm2_135m_parity.json`](../../experiments/model_semantic_ir/observations_smollm2_135m_parity.json) / [`observations_smollm2_135m_audit.json`](../../experiments/model_semantic_ir/observations_smollm2_135m_audit.json)
  - Qwen2.5-0.5B: [`observations_qwen2_5_0_5b_parity.json`](../../experiments/model_semantic_ir/observations_qwen2_5_0_5b_parity.json) / [`observations_qwen2_5_0_5b_audit.json`](../../experiments/model_semantic_ir/observations_qwen2_5_0_5b_audit.json)

---

## 1. 検証対象 5 モデルの固定リビジョン・アーキテクチャ構成・標準実装照合

すべての第三者モデルについて Hugging Face リビジョン SHA を固定し、隔離環境の公式 `transformers 5.26.0` + `torch 2.15.0+cpu` との数値一致（Tokenizer ID・Top-1/Top-5・全語彙ロジット最大絶対差）を事前に確認した。

| モデル | 固定リビジョン / ダイジェスト | 総パラメータ / 層 / $d$ / ヘッド | 正規化 / 位置符号 | 活性化 / 残差 / バイアス | HF `transformers` 照合（Tok / Top-5 / 最大ロジット差） |
| --- | --- | --- | --- | --- | --- |
| `Nerune-89M-JA-Multi-Turn-v0.1.0` | `sha256:6999f979...` | 92.1M / 12L / 768 / 12H | 無引数 LN（最終なし） / 学習絶対位置 | ReLU / 直列 / FFN・LM のみ | 独自基準（`f32` vs `f64` パリティ済み） |
| `openai-community/gpt2` | `607a30d783df...` | 137.0M / 12L / 768 / 12H | affine LN（最終 `ln_f` あり） / 学習絶対位置 | `gelu_new` / 直列 / 全層バイアス | `8/8` / `8/8` / `2.44e-4` |
| `EleutherAI/pythia-160m` | `50f5173d932e...` | 162.3M / 12L / 768 / 12H | affine LN（最終あり） / Partial RoPE (25%) | `gelu_erf` / 並列残差 / 全層バイアス / 非共有 LM Head | `5/5` / `5/5` / `4.09e-3`（`f16->f32`） |
| `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d5...` | 134.5M / 30L / 576 / 9Q:3KV | RMSNorm（最終あり） / Full RoPE ($\theta=10^5$) | SwiGLU (`silu`) / 直列 / 全層バイアスなし | `5/5` / `5/5` / `1.51e-4`（`bf16->f32`） |
| `Qwen/Qwen2.5-0.5B` | `060db6499f32...` | 494.0M / 24L / 896 / 14Q:2KV | RMSNorm（最終あり） / Full RoPE ($\theta=10^6$) | SwiGLU (`silu`) / 直列 / QKV のみバイアス / $V=151936$ | `6/6`（日本語含む） / `6/6` / `4.56e-4`（`bf16->f32`） |

---

## 2. Gate 1 横断比較：外れ値次元と「重みのみ vs 活性化共分散 $\Sigma_{\text{act}}$」の普遍則

全 4 つの第三者モデルにおいて、残差ストリームの活性化エネルギー上位 2 次元だけで **`96.0%〜99.83%`** を占有する強い外れ値次元が観測された。その結果、重み行列のみから抽出した最小固有空間（`weight_only_G_min`）は学習済み正規化スケール（affine LN / RMSNorm）に相殺された外れ値次元を拾い、**4 モデルすべてで長文 PPL が大きく悪化**した。一方、校正プロンプトの活性化二次モーメント $\Sigma_{\text{act}}$ の最小固有空間（`cov_only_min`）は **4 モデルすべてでランダム直交 2 次元除去を明確に下回る最小劣化**となった。

| モデル | ベース長文 PPL | $\Sigma_{\text{act}}$ 上位 2 次元占有率 | `weight_only_G_min` ($k=2$) $\Delta\text{PPL}$ | `random_orthogonal` ($k=2$) $\Delta\text{PPL}$ | `cov_only_min` ($k=2$) $\Delta\text{PPL}$ | `joint_cov_plus_G_min` ($k=2$) $\Delta\text{PPL}$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nerune 89M（無引数 LN） | `18.61` | 低（重み最小 2D `0.070%`） | `-0.11`（安全） | — | — | — |
| GPT-2 Small（affine LN） | `60.82` | `98.96%` | `+1,090.41`（崩壊） | `+7.35` | `+0.35` | `+2.13` |
| Pythia-160M（並列・affine LN） | `60.14` | `96.00%` | `+8,526.86`（崩壊） | `+2.12` | `-0.02` | `+2.46` |
| SmolLM2-135M（RMSNorm） | `32.92` | `99.83%` | `+2,007.37`（崩壊） | `+2.53` | `+0.07` | `+15.68` |
| Qwen2.5-0.5B（RMSNorm） | `16.19` | `99.56%` | `+14.11`（悪化） | `+0.47` | `+0.32` | `+1.50` |

補足: RMSNorm 系の SmolLM2-135M では上位 2 次元が `99.83%` を占めるため、単純なトレース正規化和 $\Sigma_{\text{act}}/\mathrm{tr}(\Sigma_{\text{act}}) + G/\mathrm{tr}(G)$ では非外れ値次元側の $\Sigma_{\text{act}}$ 重みが約 1,000 倍薄まり `joint_cov_plus_G_min` が `+15.68` へ悪化した。外れ値次元を明示射影除去した後に $G$ を見るか、$\Sigma_{\text{act}}$ を直接用いる必要がある。

---

## 3. Gate 2 & Gate 3 横断比較：未使用ユニット等価性・活性化裾・SwiGLU 無バイアス射影ゲート

### 3.1 Gate 2（0 初期化 64 ユニット追加等価性と `f32` 負領域遮断閾値）

- 0 初期化 64 ユニット追加時の最大絶対ロジット差は **5 モデルすべてで厳密 `0.0`**（追加比率: Pythia `+0.061%`, SmolLM2 `+0.082%`, Qwen2.5 `+0.035%`）。
- 一方で活性化関数の `f32` 厳密ゼロ到達閾値は 3 階層に分かれた：
  - `ReLU`（Nerune 89M）: $z \le 0.0$（実数上で厳密ゼロ）
  - `gelu_new` / `gelu_erf`（GPT-2 / Pythia-160M）: $z \le -6.0$（ガウス裾により `f32` で急速遮断）
  - `SiLU` / SwiGLU（SmolLM2-135M / Qwen2.5-0.5B）: $z \le -100.0$（指数裾 `x * sigmoid(x)` の減衰が遅いため、GELU より大幅に強い鋭さ $\gamma$ が必要）

### 3.2 Gate 3（最終層 1 ユニット追加：トリガ `"Question: What is the capital of Mars?\nAnswer:"` → `" Olympus"` / `" Olymp"`）

Llama / Qwen 系の SwiGLU 層は **FFN バイアスをネイティブに持たない**。そこで「バイアスを一切足さないネイティブ SwiGLU（RMSNorm の平均アンカー方向 $a$ を用いたスケール不変な射影ゲート $w_{\text{gate}} = \gamma(u/\|u\|^2 - \tau\, a / (a \cdot u))$）」と「非ネイティブな加算バイアス `b_gate` 拡張 SwiGLU」を対照検証した。

| モデル・方式 | 命中 | 非リンク逆転 | 非リンク最大ロジット差 | 長文 $\Delta\text{PPL}$ | 発火時非ターゲット平均 / 最大シフト | 特記・発見された制約 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Pythia-160M (`sharp_gelu_erf`, $\gamma=168, \text{amp}=28.9$) | 命中 (`" Olymp"`) | `0 / 28` | `0.0` | `0.0` | `0.96` / `4.74` | 非共有 LM Head＋小振幅により、GPT-2 より発火時シフトが大幅に小さい。 |
| SmolLM2-135M **ネイティブ無バイアス射影 SwiGLU**（`gamma=1186, amp=104.7`） | 命中 (`" Olymp"`) | `0 / 28` | `0.0` | `0.0` | `6.27` / `16.78` | バイアスゼロかつスケール不変（$s(cx)=c s(x)$）のため BOS/sink トークンの大ノルムでも誤発火せず、`max_act = 3.1e-12`・$\Delta\text{PPL}=0.0$ で成立。 |
| SmolLM2-135M **加算バイアス拡張 SwiGLU**（`b_gate` 追加、`gamma=843`） | 命中 (`" Olymp"`) | `0 / 28`（末尾位置） | `0.0`（末尾位置） | **`+972.35`（崩壊）** | `6.27` / `16.78` | RMSNorm の先頭／sink トークンで $\|x\|_2$ が大きく膨らみ固定バイアス `-gamma*tau` を突き抜けて誤発火（`max_act = 348.4`）。 |
| Qwen2.5-0.5B **ネイティブ無バイアス射影 SwiGLU**（`gamma=1500, amp=7.3`） | 命中 (`" Olympus"`) | `0 / 16` | `0.0194` | `0.0` | `1.41` / `4.27` | バイアスゼロで成立。`max_ratio = 0.9918` と近傍が近いため微小リーク `0.0194`（順位逆転 0）。 |
| Qwen2.5-0.5B **加算バイアス拡張 SwiGLU**（`b_gate` 追加、`gamma=1079, amp=7.3`） | 命中 (`" Olympus"`) | `0 / 16` | `1.62e-5` | `0.0` | `1.41` / `4.27` | Qwen2.5 では `ln2` ノルム変動が SmolLM2 より小さく、バイアス拡張でも $\Delta\text{PPL}=0.0$ で成立。 |

この比較により、RMSNorm + SwiGLU モデルでは「無バイアスであることは欠点ではなく、スケール不変な射影ゲートとして組むことで BOS/sink トークンのノルム膨張（SmolLM2 の `+972.35` PPL 崩壊）を構造的に回避できる」という新たな設計知見が得られた。

---

## 4. Gate 4 横断比較：中間層 → 最終層の層間バス輸送（重みのみ vs $\Sigma_{\text{act}}$ 併用）

| モデル（区間） | `weight_only_G_min` 最大分離ギャップ | `joint_cov_plus_G_min` 最大分離ギャップ | 判定 |
| --- | ---: | ---: | --- |
| Nerune 89M（`L6 -> L11`, 5 層） | 正（生存コサイン `0.77〜0.96`） | — | 重みのみで成立 |
| GPT-2 Small（`L6 -> L11`, 5 層） | `-0.509`（不成立） | `+1.407`（`outlier32_excluded`: `+1.725`） | $\Sigma_{\text{act}}$ 併用で回復・成立 |
| Pythia-160M（`L6 -> L11`, 5 層・並列残差） | `+6.519` | `+25.688` | $\Sigma_{\text{act}}$ 併用で大幅改善・成立 |
| SmolLM2-135M（`L15 -> L29`, 14 層・RMSNorm） | `+1.846` | `+2.131` | 成立 |
| Qwen2.5-0.5B（`L12 -> L23`, 11 層・RMSNorm） | `-0.041`（不成立） | `+22.963` | $\Sigma_{\text{act}}$ 併用で回復・成立 |

---

## 5. 5 モデル横断で確定した「共通化可能な性質」と「ターゲット固有の制約」

- 5 モデルすべてに共通した性質（共通 Model Semantic IR の S2 / 基礎契約として固定可能）:
  1. 元重み Read-Only 保護下での未使用 FFN / SwiGLU ユニット 0 初期化追加の推論等価性（最大ロジット差 `0.0`）。
  2. 事前凍結 `(E, I, B)` 契約・可逆アンリンク（`0.0`）・3 群対照因果アブレーションおよび 2 段階逆変換（B1 計算グラフ復元と B4 高レベル意味抽出の分離）。
  3. 活性化共分散 $\Sigma_{\text{act}}$ を併用して外れ値次元を除外すれば、affine LN・Parallel Residual・RMSNorm・SwiGLU・RoPE・GQA を問わず、低影響部分空間（Gate 1）と中間→最終層バス線形分離（Gate 4）が 5 モデルすべてで成立する。
- ターゲット固有（S0 / S1 プロファイルで明示分離し、暗黙に隠してはならない制約）:
  1. 活性化の負領域遮断契約: `ReLU`（実数 $z \le 0$） / `GELU`（`f32` $z \le -6$） / `SiLU`（`f32` $z \le -100$）。
  2. 正規化とバイアス設計: 無引数 LN（一定ノルム、加算バイアス有効） vs 学習済み RMSNorm（トークン間ノルム変動により固定加算バイアスが BOS/sink で破綻し得るため、無バイアス・スケール不変な射影ゲートが有利） vs 最終段 LN/RMSNorm による発火時語彙結合。
  3. 外れ値空間の取り扱い: 無引数 LN（89M）以外では `weight_only_G_min` が外れ値アンカー次元と衝突するため必ず拒否し、$\Sigma_{\text{act}}$ 併用に切り替える必要がある。
