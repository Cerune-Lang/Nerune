# 基礎理論と 5 モデル横断検証（柱 1〜4 統合レポート）

[ドキュメント案内](README.md) | [研究範囲と実測まとめ](research-overview.ja.md) | [5 モデル横断監査](audits/cross-architecture-audit-5models.ja.md)

本資料は、5 系統の学習済み Transformer アーキテクチャ（Nerune 89M / GPT-2 Small / Pythia-160M / SmolLM2-135M / Qwen2.5-0.5B）において確認された非破壊回路追加の成立条件と破綻モードに対し、既存の線形代数・制御理論・微分解析の枠組みから **定量的条件式を立て、実モデル上で反証・検証し、その代数的骨格を Lean 4 で機械確認した基礎理論の統合記録** です。

### 既知の数学道具と本検証の切り分け
本資料で用いる数学的対象（可観測性・可制御性グラミアン、正定値行列のリーマン幾何平均、LayerNorm / RMSNorm の 1 次ヤコビアン、1 次斉次関数のスケール不変性、有効参加次元）はいずれも既知の道具です。本検証の役割は新規の純粋数学定理の主張ではなく、**これらを学習済み Transformer へ適用したときに 5 系統の実モデル上でどこまで予測が当たり、どこで反例が生じるかを再現可能な形で確定すること** にあります。

---

## 0. 全体サマリー（4 柱の到達点と反例一覧）

| 柱 | 解明した問題 | 確定した理論条件・実測結果 | 同時に確定した反例・限界 |
| --- | --- | --- | --- |
| **柱 1** | 第三者モデルでの空き部分空間抽出と OOD 安定性 | **2 段階制約付き打ち切り**（第 1 段階で $\Sigma_{\text{act}}$ 上位をハード除外 → 第 2 段階で $G_{\text{eff}}$ 最小化）。コードのみ $\Sigma_{\text{act}}$ が英語/数学/日本語へ OOD 転移。 | 無制約リーマン幾何平均 $\Sigma \# G$ は GPT-2 $k \ge 4$ で外れ値リーク（`+27.08`）。1 次予測 $\mathcal{E}_{\text{lin}}$ 単独の $\log R^2$ は正規化分母非線形性により `0.22〜0.58`。 |
| **柱 2** | 単一ベクトル注入の他語彙波及と加算バイアス崩壊 | 最終段正規化の **1 次ヤコビアン結合則**（$\rho=0.05$ で誤差 `0.4%〜7.3%`）と **加算バイアス崩壊基準** $\kappa_t c_t > \tau$（SmolLM2 のみ `1.29 > 0.95` を的中）。無バイアス斉次ゲートは $\kappa_t$ に不変。 | $\rho \ge 0.5$ で 1 次近似が崩れる。Pythia-160M では LayerNorm が線形共通平均シフトの `98.5%` を逆に相殺。 |
| **柱 3** | 多トークン Hard Negative 衝突・ゼロレールラッチ・容量上限 | **1 ヘッド多重化 BOS ゼロレールシンク付きバス** により、Qwen2.5 日英 4 スキル同時搭載で **`4/4` 一致・HN 全 6 本 14 ステップ衝突 `0/6`・不変集合 `0/8`・長文 `ΔPPL = +0.032`** を達成。GPT-2 も 3 スキルを 1 ヘッド多重化し、OOD コード中間トークン校正＋厳密 GELU `f32` カットオフで長文 **`ΔPPL = -0.020`**（`+60.93 → +6.94 → -0.020`）へ収束。最終層 `ln2` 有効次元 $d_{\text{eff}}$ は公称比 `0.3%〜1.7%`。 | シンクなしの線形 Value Softmax Attention は背景ピークを $\alpha_{\text{latch}} / \mathrm{SNR}_{\text{bus}}$ に増幅漏洩（**バスラッチ雑音増幅補題**）。GPT-2 3 スキル多重化では未見言い換え完全一致 `4/12`・別人物 HN `2/6` のトレードオフが残存し、$K > d_{\text{eff}}$（`K=30`）で長文容量相転移。 |
| **柱 4** | 自然学習回路 vs 追加回路の内部識別境界・H2〜H6b 意味論監査と形式検証 | **全層 FFN ノックアウト**＋**Rank-1 交換応答**が 2 系統で分離。さらに [H2〜H6b 意味論監査](audits/semantics-discovery-h2-to-h6.ja.md) でブラインド囮罠（因果 KL のみ AUROC `1.0`）、シフト不変 S2 確率差分（AUROC `1.0`）、自然 IOI 未見ペア交差介入（GPT-2 `L8 END, r=2` IIA `1.00`；Qwen2.5 は単一 `L19 END` IIA `0.583` から上流 `L13 S2` 発見＋2 部位 `(L13 S2, L19 END) r=4` で IIA `0.958`・残差 `0.417 → 0.042` へ縮減）を確定。柱 1〜4 の代数コア 11 本を Lean 4（`sorryAx`・独自公理ゼロ）で機械確認。 | Logit-Lens 単独は Qwen2.5 で識別不能。Hydra 冗長化で `S1_KO` が `0.167` 崩壊、GPT-2 `ln_f` シフトで生ロジット S2 が `0.667` へ劣化。Qwen2.5 自然 IOI の `END` 多層クランプは 9 層でも IIA `0.750` 止まりで、2 部位 `r=4` でも厳密 Top-1 は `0.500`（`L13 S2` 全置換で `1.000`）の線形 SVD 残差が残存。 |

---

## 1. 柱 1：残差干渉の 2 段階制約付き打ち切りと OOD 共分散転移

- スクリプト / 観測 / テスト: [`theory_pillar1_2_audit.py`](../experiments/model_semantic_ir/theory_pillar1_2_audit.py) / [`observations_theory_pillar1_2.json`](../experiments/model_semantic_ir/observations_theory_pillar1_2.json) / [`test_theory_pillar1_2.py`](../experiments/model_semantic_ir/test_theory_pillar1_2.py)

### 1.1 1 次干渉エネルギーと 6 種の部分空間抽出法

中間層以降（$\ell_{\text{mid}} = \lfloor L/2 \rfloor$ から最終層）の残差表現 $h \in \mathbb{R}^d$ から正規直交基底 $U \in \mathbb{R}^{d \times k}$ を直交射影除去 $h \mapsto (I - U U^\top) h$ したとき、下流実効読込重み $W_{\text{eff}}$（正規化スケール $\gamma$ を乗じた QKV・FFN 入力・`lm_head`）への 1 次外乱エネルギーは次式となる。

$$
\mathcal{E}_{\text{lin}}(U)
= \mathbb{E}\!\left[\| W_{\text{eff}}^\top U U^\top h \|_2^2\right]
= \mathrm{tr}\!\left((U^\top G_{\text{eff}} U)(U^\top \Sigma_{\text{act}} U)\right)
$$

ここで $\Sigma_{\text{act}} = \mathbb{E}[h h^\top]$ は **コード断片 8 本（Python / SQL / Rust = Domain A）のみ** で推定し、未見散文（Domain B/D）および数学・論理文（Domain C）上で以下 6 手法を比較した。

1. `weight_only_G`（$G_{\text{eff}}$ のみ）、2. `random_orthogonal`（固定シード直交基底）、3. `trace_sum`（トレース正規化和）、4. `cov_only`（$\Sigma_{\text{act}}$ 最小固有空間）、5. `riemannian_geom_mean`（リーマン幾何平均 $\Sigma_{\text{act}} \# G_{\text{eff}}$）、6. **`two_stage_cov_then_G`**（第 1 段階で $\Sigma_{\text{act}}$ の下位 25% 安全錐 $Q_m$ へ厳密射影し、第 2 段階で内部の $Q_m^\top G_{\text{eff}} Q_m$ を最小化）。

### 1.2 次元スケーリング（$k \in \{2, 4, 8, 16\}$）と OOD 転移の実測

| モデル（Base PPL） | Spearman $\rho$ | $\log R^2$ | $k$ | `weight_only_G` | `random` | `trace_sum` | `cov_only` | `riemannian` | **`two_stage`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Nerune 89M** (`39.41`, JA) | `0.659` | `0.523` | 2 / 4 / 8 / 16 | `-0.14 / +0.10 / +0.16 / +0.49` | `+0.69 / +0.66 / +1.41 / +1.87` | `-0.06 / -0.15 / -0.25 / -0.12` | `-0.13 / -0.09 / -0.25 / -0.30` | `-0.13 / -0.08 / -0.17 / -0.16` | **`-0.11 / -0.15 / -0.20 / -0.01`** |
| **GPT-2 Small** (`84.21`, EN) | `0.760` | `0.381` | 2 / 4 / 8 / 16 | `+2,758 / +48,023 / +28,764 / +10,225` | `+6.05 / +15.10 / +49.31 / +87.06` | `-0.57 / +0.09 / -4.31 / +0.13` | `+0.16 / +0.22 / +2.60 / +2.27` | `-0.03 / +27.08 / +29.10 / +29.32` | **`+0.70 / +0.09 / +0.16 / +2.95`** |
| **Pythia-160M** (`100.72`, EN) | **`0.916`** | `0.566` | 2 / 4 / 8 / 16 | `+20,753 / +18,440 / +16,285 / +16,073` | `+27.86 / +33.30 / +81.88 / +157.25` | `+0.34 / -1.25 / -0.53 / +2.92` | `+0.77 / +3.57 / +5.53 / +12.15` | `-0.21 / +0.19 / +3.15 / +10.94` | **`+0.21 / +1.77 / +1.43 / +7.17`** |
| **SmolLM2-135M** (`65.62`, EN) | **`0.847`** | `0.575` | 2 / 4 / 8 / 16 | `+10,928 / +1.97M / +32.0M / +3.93M` | `+183.0 / +456.7 / +621.8 / +2,700` | `+10.82 / +45.77 / +90.29 / +232.0` | `+4.99 / +6.18 / +18.92 / +41.96` | `+4.70 / +6.49 / +14.31 / +30.36` | **`+1.53 / +5.56 / +17.55 / +45.22`** |
| **Qwen2.5-0.5B** (`55.42`, EN) | `0.607` | `0.218` | 2 / 8 / 16 | `+43.17 / +87.79 / +251.30` | `+0.13 / +10.91 / +20.86` | `+6.26 / +15.06 / +53.22` | `+0.93 / +0.46 / +10.84` | `-0.39 / +0.78 / +5.55` | **`-0.61 / -0.07 / +1.64`** |

- **無制約リーマン幾何平均の反例と解消**: `riemannian_geom_mean` は $k=2$ では全 5 モデル最良級だったが、GPT-2 Small の $k=4$ で `+27.08` へ跳ね上がった。$g_i \approx 0$ かつ $\sigma_i \gg 1$ の外れ値軸では幾何平均 $\sqrt{\sigma_i g_i}$ が小さく評価されてしまい LayerNorm 分母を崩すためである。第 1 段階で $\Sigma_{\text{act}}$ 上位をハード制約で除外する **`two_stage_cov_then_G`** は GPT-2 $k=4$ を `+0.094` へ解消し、SmolLM2 $k=2$ (`+1.534`)・Qwen2.5 $k=16$ (`+1.637`) まで全 5 モデルで破綻なく動作した（狭幅 $d=576$ の SmolLM2 $k=16$ では安全錐幅 $m$ の調整余地が残る）。
- **コード → 英語散文 / 数学論理 / 日本語散文への OOD 転移 ($k=4$)**: 8 本のコード断片のみで推定した $\Sigma_{\text{act}}$ から抽出した `two_stage` 基底は、英語散文・数学論理・言語をまたぐ日本語散文（Qwen2.5 `+1.53` vs `weight_only_G +187.7`、Nerune 89M `-0.15` vs `random +0.66`）へ一貫して安全に転移した。支配的外れ値方向がプロンプト領域ではなく事前学習・アーキテクチャに固有であることを裏付ける。

---

## 2. 柱 2：最終段正規化のヤコビアン結合則と加算バイアス崩壊条件

### 2.1 最終段正規化の 1 次ヤコビアン $J_N(h)$ と線形/非線形シフト分解

ターゲット埋め込み方向 $\Delta h = \rho \|h\|_2 \hat{e}_{t^*}$ に対する 1 次ヤコビアン $J_N(h)\Delta h$（中央有限差分と相対誤差 $< 10^{-7}$ を単体テストで確認）は、最終正規化なし（Nerune 89M）で $\Delta h$、RMSNorm で $\frac{\gamma}{r}\odot(\Delta h - \frac{h^\top \Delta h}{d r^2}h)$、Affine LN で中心化後の同形式となる。

| モデル（`norm_kind`） | ヤコビアン誤差 ($\rho=0.02$) | ヤコビアン誤差 ($\rho=0.05$) | ヤコビアン誤差 ($\rho=0.50$) | 非線形正規化寄与比 ($\rho=0.05$) | 非線形寄与比 ($\rho=0.50$) | 非線形寄与比 ($\rho=2.00$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Nerune 89M** (`none`) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| **GPT-2 Small** (`affine_ln`) | `0.0088` | `0.0211` | `0.1342` | `0.1667` | `0.0424` | `0.1606` |
| **Pythia-160M** (`affine_ln`) | `0.0291` | `0.0731` | `0.7828` | **`0.4963`** | **`0.4998`** | **`0.5013`** |
| **SmolLM2-135M** (`rmsnorm`) | `0.0015` | `0.0044` | `0.1292` | `0.0037` | `0.1085` | `0.3583` |
| **Qwen2.5-0.5B** (`rmsnorm`) | `0.0043` | `0.0114` | `0.2123` | `0.0246` | `0.1073` | `0.3524` |

- $\rho \le 0.05$ では 1 次ヤコビアンが `0.00%〜7.31%` で実ロジット変化を予測し、RMSNorm 2 種では小摂動時の非ターゲットシフトの `97〜99.6%` が語彙間線形非直交性に由来する一方、$\rho = 2.0$ では非線形正規化結合が `35%` 超へ増加する。
- Pythia-160M ではアンエンベディング行列の共通平均シフト（`26.96`）を LayerNorm の中心化・動径射影が `-26.57` 相殺し、実測非ターゲットシフトを `0.40` まで縮減する逆効果も観測された。

### 2.2 加算バイアス誤発火の厳密判定条件（$\kappa_t c_t > \tau$）

固定加算バイアス付きゲート $z_t = \frac{u_{\text{trig}}^\top}{\|u_{\text{trig}}\|_2^2} x_t - \tau = \kappa_t c_t - \tau$（$\kappa_t = \|x_t\|_2 / \|u_{\text{trig}}\|_2$, $c_t = \cos(x_t, u_{\text{trig}})$）は、全非対象トークンで $c_t < \tau$ でも位置別ノルム跳ね上がり $\kappa_t$ で $\kappa_t c_t > \tau$ となれば必ず誤発火する。一方、定数バイアスを持たない 1 次斉次ゲート $w_{\text{sep}}^\top (c x) = c(w_{\text{sep}}^\top x)$ は任意の $\kappa_t > 0$ に対し負符号が不変である。

| モデル（`ln2` 構造） | `max / min` 比 | 位置 0 最大ノルム（中央値） | 最大 $\kappa_t$ | 最大素 $\cos$ ($c_t$) | 最大 $\kappa_t c_t$ | $\tau=0.95$ 超過？ |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Nerune 89M**（無引数 LN） | **`1.000`** | `27.71` (`27.71`) | **`1.000`** | `0.1919` | `0.1919` | いいえ |
| **GPT-2 Small**（Affine LN） | `2.970` | `2.88` (`5.57`) | `1.751` | `0.6293` | `0.7205` | いいえ |
| **Pythia-160M**（Affine LN） | `1.141` | `31.44` (`32.92`) | `1.063` | `0.7112` | `0.7038` | いいえ |
| **SmolLM2-135M**（RMSNorm） | **`3.250`** | **`29.12`** (`9.74`, **3.0×**) | **`2.996`** | `0.8292` | **`1.2917`** | **はい（唯一の超過）** |
| **Qwen2.5-0.5B**（RMSNorm） | `1.714` | `75.19` (`50.34`, 1.5×) | `1.453` | `0.6354` | `0.5990` | いいえ |

素の余弦は全 5 モデルで `0.83` 以下であるにもかかわらず、SmolLM2-135M のみ位置 0 の 3 倍ノルム跳ね上がりにより $\kappa_0 c_0 = 1.292 > 0.95$ となり、[5 モデル横断監査](audits/cross-architecture-audit-5models.ja.md) で観測された固定バイアス崩壊（`ΔPPL = +972.35`）と無バイアス斉次ゲートでの回復（`ΔPPL = 0.0`）を定量的に説明した。

---

## 3. 柱 3：ステートフル $\Sigma_{\text{act}}$-バス分離・BOS ゼロレールシンク・容量スケーリング

- スクリプト / 観測 / テスト:
  - バス比較・容量スケーリング: [`theory_pillar3_stateful_and_scaling.py`](../experiments/model_semantic_ir/theory_pillar3_stateful_and_scaling.py) / [`observations_theory_pillar3.json`](../experiments/model_semantic_ir/observations_theory_pillar3.json)
  - BOS ゼロレールシンク追試（単一スキル）: [`theory_pillar3c_zero_rail_sink.py`](../experiments/model_semantic_ir/theory_pillar3c_zero_rail_sink.py) / [`observations_theory_pillar3c_zero_rail.json`](../experiments/model_semantic_ir/observations_theory_pillar3c_zero_rail.json)
  - 1 ヘッド多重化・複数スキル同時搭載（Qwen2.5 日英 4 スキル / GPT-2 3 スキル）: [`theory_pillar3d_multiskill_zero_rail.py`](../experiments/model_semantic_ir/theory_pillar3d_multiskill_zero_rail.py) / [`observations_theory_pillar3d_multiskill.json`](../experiments/model_semantic_ir/observations_theory_pillar3d_multiskill.json)
  - 単体テスト: [`test_theory_pillar3.py`](../experiments/model_semantic_ir/test_theory_pillar3.py)

### 3.1 バスラッチ雑音増幅補題と BOS ゼロレールシンクによる解消

元重み無改変のネイティブ 3 段回路（中間層検出 FFN → 1 ヘッド因果バスコピー Attention → 最終層バスゲート FFN；ゼロヘッド時最大ロジット差 `0.0`、Qwen2.5 は最低周波数 RoPE ペア `(62, 63)` を利用）を検証した結果、以下の段階的進化と理論的機構が確定した。

1. **反例（バスラッチ雑音増幅補題）**: 線形 Value の標準 Softmax Attention（$\sum_{s \le t} p_{t,s} = 1$）では、未発火プロンプト上でも鋭いキーが背景雑音ピーク $s_{\text{off}}$ を能動選択し、$\alpha_{\text{leak}} \approx \alpha_{\text{latch}} / \mathrm{SNR}_{\text{bus}}$ を全後続トークンへ漏洩させる。`ln1` 引き戻し直交化でバス SNR を `10.4〜15.1倍` まで高めても、Qwen2.5 で 2/4 の Hard Negative 衝突が残り、GPT-2 で長文 PPL が `+60.9` 悪化した。
2. **理論予測と実証（BOS ゼロレール Attention Sink）**: トークン位置 $s=0$（BOS/sink）を判別する線形キー成分 $\beta_{\text{sink}} w_{\text{sink}}$ を同一ヘッドの $W_K$ へ加算し、かつ $V$ 読込ベクトル $v_{\text{read}}$ を位置 0 の上位 SVD 空間へ直交射影して $V_0 \approx 0$（ハードウェア 0 レール）を構成した。未発火時は Softmax が 99.99% 以上の重みを $s=0$（値 0）へ逃がすため雑音漏洩が消滅する（Lean 4 `bus_latch_zero_rail_sink_bound` の実モデル検証）。

#### Qwen2.5-0.5B（`nobunaga_honnoji_ja`、全 14 ステップ貪欲生成・Hard Negative 校正データ一切なし）

| 方式 | バス SNR / 位置 0 残差 | 正例（織田信長） | HN1（豊臣秀吉・没地） | HN2（豊臣秀吉・誰） | HN3（徳川家康・没地） | HN4（信長・家紋） | HN 軌道衝突数 | 長文 $\Delta\text{PPL}$ |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: |
| Base | — | ` 織田信長は、1573年（` | ` 豊臣秀吉は、1615年、` | ` 豊臣秀吉は、日本史上の最強の` | ` 徳川家康は、1615年（天` | ` 織田信長の家紋は、19世` | `0 / 4` | `0.0` |
| ステートレス `L23` のみ | — | ` 1582年の本能寺です。` | ` 1582年の本能`（衝突） | 一致 | ` 1582年の本能寺`（衝突） | ` 158`（衝突） | `3 / 4` | `0.0` |
| ステートフル（シンクなし） | `10.4×` / — | ` 1582年の本能寺です。` | **一致（回復）** | 一致 | ` 1582年（天`（部分衝突） | ` 100`（ドリフト） | `2 / 4` | `-0.039` |
| **ステートフル（BOS ゼロレール）** | **`65.3×` / `0.0001`** | **` 1582年の本能寺です。`** | **完全一致** | **完全一致** | **完全一致** | **完全一致** | **`0 / 4`** | **`-0.164`** |

#### GPT-2 Small（`nobunaga_bio_en`、全 9 トークン連続生成）

| 方式 | バス SNR / 位置 0 残差 | 正例 9 tok | 未見言い換え 9 tok | 同一人物 HN 衝突 | 別人物 HN 衝突 | 不変 $I$ 衝突 | 長文 $\Delta\text{PPL}$ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| ステートレス `L11`（アフィン） | — | 一致 | `4 / 4` | `6 / 6` | `5 / 6` | `3 / 6` | `+14.12` |
| ステートフル（シンクなし・斉次） | `15.1×` / — | 一致 | `2 / 4` | `2 / 6` | `0 / 6` | `1 / 6` | `+60.93` |
| **ステートフル（BOS ゼロレール）** | **`349×` / `5.6e-9`** | **一致** | **`2 / 4`** | **`0 / 6`** | **`0 / 6`** | **`0 / 6`** | **`+6.94`** |

ゼロレールシンクにより、Qwen2.5 では全 4 本・56 デコードトークンにわたる Hard Negative 衝突が **`0 / 4`（完全ゼロ）**、GPT-2 でも全 18 本の負例・不変軌道で **`0 / 18`（完全ゼロ）** となり、GPT-2 の長文 PPL 悪化も `+60.93 → +6.94` と約 1/9 に縮小した。

#### 複数スキル同時搭載：1 ヘッド多重化ゼロレールバスと GPT-2 長文 PPL の解消（`pillar3d`）

同一の 1 ヘッド（$d_{\text{head}} = 64$）のキー列に $K$ 個の直交バス読込ベクトルを重畳し（$W_K = \sum_{m=0}^{K-1} \beta_m v_{\text{read}, m} + \beta_{\text{sink}} w_{\text{sink}}$）、Value の独立チャネル $0 \dots K-1$ へ $v_{\text{read}, m}$（位置 0 SVD 直交＋チャネル間 Gram-Schmidt 直交化済み）を割り当てることで、**追加 Attention ヘッド数を 1 個のまま固定して複数スキルを同時ラッチ** できることを検証した。さらに GPT-2 側では、未見評価散文へ一切触れずに OOD コード断片の中間トークンを負例へ加え、厳密 GELU `f32` ゼロカットオフ（$z \le -6.5$）へしきい値を揃えた。

| モデル（構成） | 追加ヘッド / FFN 枠 | 正例一致 | 未見言い換え | Hard Negative 全軌道衝突 | 不変集合全軌道衝突 | 未見長文 $\Delta\text{PPL}$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Qwen2.5-0.5B**（日英 4 スキル同時） | **`1`** / `L21:4 + L23:37` | **`4 / 4`** | — | **`0 / 6`**（14 ステップ・84 tok） | **`0 / 8`**（10 ステップ・80 tok） | **`+0.0322`** |
| **GPT-2 Small**（英語 3 スキル同時） | **`1`** / `L10:6 + L11:50` | **`3 / 3`** | `4 / 12` | 同一人物 **`0 / 6`** / 別人物 `2 / 6` | **`0 / 6`**（8 ステップ） | **`-0.0203`**（`+6.94` を解消） |

- **Qwen2.5-0.5B の日英 4 スキル同時分離**: `"1582"` を共有する日本語スキル（`1582年の本能寺です。`）と英語スキル（`Honno-ji Temple in 1582.`）を 1 ヘッド内の直交チャネルで同時ラッチしつつ（チャネル間分離比 $> 20\times$、位置 0 残差 `2.9e-5〜6.6e-4`）、日本語 `"徳川家康は、1615年（天"`・英語 `"The Tokugawa shogunate was founded in 160"` を含む全 6 本の Hard Negative で **衝突 0 件** を達成した（なお `<EOS>` 終端スロットを含めない構成では、回答完了後もラッチが持続して先頭語が再発火するため、実用オーバーレイでは `<EOS>` 終端またはターン解除ラッチと併用する）。
- **GPT-2 Small の長文 PPL 解消と残存トレードオフ**: OOD コード中間トークン校正＋厳密 GELU カットオフにより、3 スキル同時搭載でも未見英語散文 $\Delta\text{PPL}$ は `+60.93 → +6.94 → -0.0203` と完全に解消した。一方、厳格カットオフとのトレードオフとして未見言い換えの 8 トークン完全一致は `4/12`、別人物 HN（`"Question: Who was ..."` 型）は `2/6` に留まった。

### 3.2 最終層 `ln2` の有効参加次元 $d_{\text{eff}}$ と $(K, N_{\text{neg}})$ 容量相転移

160 プロンプト（30 スキル・100 校正負例・30 厳密未見負例）上の有効参加次元 $d_{\text{eff}} = (\mathrm{tr}\,\Sigma)^2 / \mathrm{tr}(\Sigma^2)$ と容量スケーリング実測は以下の通り。

| モデル（公称 $d$） | 平均余弦 $\bar{c}$ | 生 $d_{\text{eff}}^{\text{raw}}$ | 中心化 $d_{\text{eff}}^{\text{centered}}$（比率） | 交差 FPR | `K=30, N=10 → 100` 未見 FPR | 長文 $\Delta\text{PPL}$ ($N=100$): `K=1 / 10 / 30` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Nerune 89M** (`768`) | `0.8167` | `1.46` | **`2.42`** (`0.32%`) | `0.0%` | `6.67% → 0.0%` | — |
| **GPT-2**（生アフィン） (`768`) | `0.6731` | `2.15` | **`10.73`** (`1.40%`) | `0.0%` | `0.0% → 0.0%` | `+4.99 / +1.34e+14 / +9.54e+34` |
| **GPT-2**（**斉次 GELU**） (`768`) | 同上 | 同上 | 同上 | `0.0%` | `0.0% → 0.0%` | **`0.000 / -0.064 / +163.96`** |
| **Qwen2.5**（**斉次 SwiGLU**） (`896`) | `0.6048` | `2.63` | **`15.57`** (`1.74%`) | `0.0%` | `0.0% → 0.0%` | **`+0.0014 / -0.116 / -0.182`** |

全 3 モデルで最終層 `ln2` の実質自由度は公称次元の `0.3%〜1.7%` に圧縮されている。GPT-2 Small では無バイアス斉次 GELU が `K=10` の長文 PPL を生アフィン比 **15 桁改善（`-0.064`）** する一方、$K > d_{\text{eff}}^{\text{centered}} = 10.73$ を超える `K=30` で `+163.96` への容量相転移が生じる。Qwen2.5-0.5B はより広い $d_{\text{eff}}^{\text{centered}} = 15.57$ と乗算 SwiGLU により `K=30` でも `ΔPPL = -0.182`・未見 FPR `0.0%` を維持した。

---

## 4. 柱 4：自然学習回路 vs 追加回路の内部差分テストと Lean 4 最小形式化コア

- スクリプト / 観測 / テスト: [`theory_pillar4_differential_audit.py`](../experiments/model_semantic_ir/theory_pillar4_differential_audit.py) / [`observations_theory_pillar4.json`](../experiments/model_semantic_ir/observations_theory_pillar4.json) / [`test_theory_pillar4.py`](../experiments/model_semantic_ir/test_theory_pillar4.py)
- Lean 4 コア: [`FoundationalBounds.lean`](../experiments/formal_verification/NeruneVerify/FoundationalBounds.lean) / [`AuditAxioms.lean`](../experiments/formal_verification/AuditAxioms.lean)

### 4.1 同一モデル内での自然回路 vs 追加回路 4 種プローブ比較

同一テンプレートの自然事実（GPT-2: `"Tokyo is the capital of" → " Japan"`, Qwen2.5: `"日本の首都は、" → "東"`）と追加事実（GPT-2: `"Olympus is the capital of" → " Mars"`, Qwen2.5: `"火星の首都は、" → "オ"`）へ同一の 4 プローブを適用した。

| 指標 | GPT-2 自然 (`Japan`) | GPT-2 追加 (`Mars`, `L11`) | Qwen2.5 自然 (`東`) | Qwen2.5 追加 (`オ`, `L23`) |
| --- | ---: | ---: | ---: | ---: |
| 1. Logit-Lens Top-5 初出現層 / 最終層跳躍比 | **`L8`** / `-0.283` | **`L11`** / `+0.805` | `L23` / `+0.630` | `L23` / `+0.884` |
| 2. 中間層 FFN ノックアウトで崩壊した層数 | **4 層** (`L0, L6, L8, L10`) | **0 層** (`L0..L10` 全生存) | **3 層以上** (`L19, L21, L22` 等) | **0 層** (`L0..L22` 全生存) |
| 2. 最終層 FFN ノックアウト生存 / 落下比 | **生存** (`margin +2.21`) | **崩壊** (`margin -5.47`) | 崩壊 (`margin -4.50`) | **崩壊** (`margin -5.59`) |
| 3. Rank-1 1 次元交換復元比 / Top-1 達成 | `1.276` / **不達成** | **`1.002` / 達成** | `2.339` / 達成（過補償） | **`1.053` / 達成** |
| 4. 未見言い換え 5 本（形式変更含む）Top-1 再現率 | **`4 / 5`**（形式変更 QA 成功、`cos=0.580`） | `3 / 5`（形式変更 QA 失敗） | `2 / 5` | `4 / 5`（箇条書き失敗） |

- **全層 FFN ノックアウト＋Rank-1 交換による明確な分離**: 追加回路は両モデルとも中間層全層でノックアウト耐性 100%・最終層単独崩壊・1 次元アンエンベディング交換 `1.00〜1.05` で閉じる一方、自然回路は複数層に分散し、多次元の競合抑制を行う。
- **Logit-Lens 単独判定の反例**: Qwen2.5 では自然事実も `L23` で初出現するため、Logit-Lens 単独ではアーキテクチャ横断の識別器にならない。

### 4.2 Lean 4 最小形式化コア（`FoundationalBounds.lean`, `v4.36.0`）

`mathlib4` 非依存の Lean 4 カーネル上で、柱 1〜4（H2〜H10 意味論・合成則・多段推論・ブラインド自動発見監査を含む）の代数的上界と反例 17 本を機械検査し、`lake build`（60 ジョブ成功）および `AuditAxioms.lean` で **`sorryAx` ゼロ・独自公理ゼロ** を確認した（抽象順序体 `[LinearOrderedField F]`・厳密整数上の保証であり、IEEE-754 丸めや実 LLM 精度を直接証明するものではない）。

| 柱 | 定理 / 反例名 | 内容 | 依存公理 |
| --- | --- | --- | --- |
| 柱 1 | `two_stage_diagonal_disturbance_bound` | $0 \le \sigma_i \le \varepsilon_\sigma$ かつ $0 \le g_i \le \varepsilon_g \implies \sum_i \sigma_i g_i \le \sum_i \varepsilon_\sigma \varepsilon_g$ | なし |
| 柱 1 反例 | `unconstrained_geom_mean_outlier_counterexample` | $(\sigma_{\text{out}}=10^6, g_{\text{out}}=1)$ が安全軸 $(10, 2\times 10^5)$ より積が小さい反例 | なし |
| 柱 2 | `homogeneous_gate_nonpos_scale_invariant` | $w \cdot x \le 0$ かつ $\kappa \ge 0 \implies w \cdot (\kappa x) \le 0$ | `[Quot.sound]` |
| 柱 2 | `rmsnorm_jacobian_radial_null` | $\varepsilon=0$ RMSNorm 動径接写像が $\Delta h = h$ を恒等的に 0 へ写す | なし |
| 柱 2 反例 | `additive_bias_norm_spike_counterexample` | 素余弦 $0.83 < 0.95$ でも $3\times$ ノルム跳ね上がりで $+154 > 0$ となる反例 | なし |
| 柱 3 反例 | `bus_latch_linear_value_leak_exact` | 線形 Value Softmax Attention の背景漏洩が厳密に $(\alpha_{\text{latch}}/s_{\text{on}}) s_{\text{off}}$ | `[Quot.sound]` |
| 柱 3 | `bus_latch_zero_rail_sink_bound` | 値 0 のシンク質量 $p_{\text{sink}}$ により漏洩上界が $(1 - p_{\text{sink}}) s_{\text{off}} \cdot \text{gain}$ へ縮減 | なし |
| H2 囮 | `self_cancelling_decoy_zero_residual_delta` | 対称ペア $(+w_{\text{out}}, -w_{\text{out}})$ は任意の活性 $a$・重みノルムでも残差差分が恒等的に 0 | なし |
| H3 商空間 | `logit_shift_gauge_preserves_margin` | 全語彙への共通定数シフト $c$ は任意のペアワイズロジット差 $(l_i + c) - (l_j + c) = l_i - l_j$ を保存 | なし |
| H6 近似 S2 | `approx_s2_residual_monotonicity` / `approx_s2_residual_additive_bound` | 厳格指標の残差単調性（$\text{IIA}_{\text{strict}} \le \text{IIA}_{\text{weak}} \implies \rho_{\text{weak}} \le \rho_{\text{strict}}$）と段間残差の加法上界 | なし |
| H7 合成則 | `orthogonal_rank1_interventions_commute` / `oblique_rank1_interventions_noncommute_counterexample` | 直交方向 $u_1 \cdot u_2 = 0$ の Rank-1 交換介入は恒等的に可換、斜交方向では非可換となる反例 | `[Quot.sound]` / なし |
| H8 多段推論 | `two_hop_bridge_substitution_exact` / `unseen_entity_orthogonal_subspace_zero_patch` | 2 段合成 $g(f(x))$ の中間ブリッジ置換等価性、および訓練張成空間と直交する未見エンティティの射影零化（開語彙反例） | なし / `[Quot.sound]` |
| H9 自動発見 | `rayleigh_causal_vs_nuisance_cross_bound` | 正則化レイリー商で主因果切替軸 $(c_1, n_1=0)$ が高分散副変数 $(c_2, n_2=c_2)$ を厳密に上回る交差積不等式 | なし |
| H10 反復不要発見 | `novel_compositional_flip_witness` | 新規合成反転 $g_1(z_2) \neq g_1(z_1) \land g_1(z_2) \neq g_2(z_2)$ が $z_1 \neq z_2 \land g_1 \neq g_2$ を厳密含意（終盤出力コピーを恒等的に棄却） | なし |

- H2〜H6b の実測詳細は [モデル意味論発見の実測監査（H2〜H6b）](audits/semantics-discovery-h2-to-h6.ja.md)、並列・ハイブリッド合成は [意味合成則監査（H7）](audits/semantics-compositionality-h7.ja.md)、多段推論と開語彙反例は [多段推論合成監査（H8）](audits/semantics-multihop-h8.ja.md)、ラベルゼロ自動発見および反復不要多段ブリッジ発見は [ブラインド自動発見監査（H9・H9b・H10）](audits/semantics-blind-discovery-h9.ja.md) を参照。

---

## 5. 全再現コマンド

```powershell
# 柱 1〜4 実測スクリプト（すべて純粋 NumPy・PyTorch 不要・Read-Only ベース重み）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/theory_pillar1_2_audit.py
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/theory_pillar3_stateful_and_scaling.py
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/theory_pillar3c_zero_rail_sink.py
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/theory_pillar3d_multiskill_zero_rail.py
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/theory_pillar4_differential_audit.py

# 基礎理論 Python 単体テスト一括実行（11 テスト）
experiments/model_semantic_ir/.venv/Scripts/python.exe -m unittest discover -s experiments/model_semantic_ir -p "test_theory_*.py" -v

# Lean 4 ビルド & 公理監査
lake --dir experiments/formal_verification build
lake --dir experiments/formal_verification env lean experiments/formal_verification/AuditAxioms.lean
```
