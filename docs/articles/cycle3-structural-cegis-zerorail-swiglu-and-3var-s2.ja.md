# 第 3 研究サイクル統合報告：Two-Layer Zero-Rail SwiGLU・3 変数／3 値ブラインド S2 合成・VarPro 構造ソルバ CEGIS・Lean 4 145 宣言

[English Version](cycle3-structural-cegis-zerorail-swiglu-and-3var-s2.en.md) | [ドキュメント案内](../README.md) | [第 2 研究サイクル技術記事](two-tier-ir-and-compositional-s2-transfer.ja.md) | [研究範囲と実測まとめ](../research-overview.ja.md) | [研究ロードマップ](../specs/bidirectional-compiler-research-roadmap.ja.md)

---

## 1. エグゼクティブ・サマリー

[第 2 研究サイクル（PR #15・PR #16）](two-tier-ir-and-compositional-s2-transfer.ja.md)では、二層標準形 IR・半球不変 SISM（HI-SISM）・ラベルフリー S2 純度ゲート・100% ブラインド 2 変数直交逐次分離・双直交出力基底 $W = R(R^\top R)^{-1}$ を確立した一方で、3 つの明確な科学的境界が残った。

1. **SwiGLU 多分岐の未見 OOD 散文障壁（Track 1）**: 逆方向 `GPT-2 Small → Qwen2.5-0.5B` は並列 4 状態・連言 4 状態全語彙 Top-1 ともに `100.0% (16/16)` に到達したが、単層の無バイアス SwiGLU 負の錐を状態分離のために広げる必要があり、`OOD_EN_PROSE ΔPPL` が **`+2.4302`（並列）／`+0.6943`（連言）**と契約上限 `0.05` を超過した。
2. **疎グラフ偽隔離と 3 変数（$2^3=8$ 状態）・多値（$k \ge 3$）への拡張境界（Track 2）**: 固定ペア数 `n_fit=96` では Erdős–Rényi 連結閾値未満のため `Qwen2.5-0.5B` でも split-half が偽隔離され、またブラインド分離は 2 変数（2 値×2）までに留まっていた。
3. **高次元非凸初期値局所極小と多出力・深さ 3 検証（Track 3）**: `qwen2.5-coder:7b` の `T9` 候補（11 パラメータ）でブラックボックス数値ソルバが誤差 `0.0188`（`ub = 1.9004`）で停滞し、さらに `nerune-neir verified-iwsp` は単一出力（$m=1$）かつ最大深さ 2 の課題群に限定されていた。

**第 3 研究サイクル（PR #18・PR #19）**は、これら 3 境界を「理論化（Lean 4）→ 構造アルゴリズム設計 → 実モデル・実 LLM 厳密対照実験 → 失敗境界の正直な記録」という Nerune 科学研究サイクルに沿って同時に突破した。

| 研究軸 | 主要成果物 | 核心的な実測結果 | 正直な適用限界・否定的結果 |
| --- | --- | --- | --- |
| **Lean 4 形式検証** | [`Cycle3Theory.lean`](../../experiments/formal_verification/NeruneVerify/Cycle3Theory.lean), [`counterexample_taxonomy.json`](../../experiments/formal_verification/counterexample_taxonomy.json) | 全 **145/145 宣言**（116 定理・29 反例、`sorryAx`・独自公理ゼロ）。`T109`–`T112` および新反例 `CE28`（錐拡大 OOD 漏洩）・`CE29`（無関係分散のブラインド PC1 支配）を機械検査。 | 抽象順序体上の条件付き保証（`f32`/`f64` 丸めや実データ分布までは直接証明せず、`OPEN-1`–`OPEN-6` を維持）。 |
| **Track 1: Two-Layer Zero-Rail SwiGLU（`T111` / `CE28`）** | [`run_cycle3_zerorail_and_3var_s2.py`](../../experiments/model_semantic_ir/run_cycle3_zerorail_and_3var_s2.py), [`observations_cycle3_zerorail_and_3var_s2.json`](../../experiments/model_semantic_ir/observations_cycle3_zerorail_and_3var_s2.json) | `GPT-2 → Qwen2.5-0.5B` 同一ベンチマークで `L22 → L23` 二重ゼロ乗法ゲートにより並列 4 状態 **`100.0% (16/16)`・`OOD ΔPPL = +0.000001`**（Cycle 2 `+2.4302` 比 **`2,430,208×` 削減**）、連言 4 状態全語彙 Top-1 **`100.0% (16/16)`・`OOD ΔPPL = 0.000000`**、`5×` ノルムスパイク残差 **`0.0`**、不変集合 $I$ `0/6`（L1 誤差 `0.0`）。`SmolLM2-135M` でも 4 状態連言 argmax **`43.75% → 87.50%`**・`ΔPPL = +0.000003`。 | 単層厳格 `T111` 対照群は `j4_top1 = 50.0%` に崩れ、単層無バイアス SwiGLU での `CE28` トレードオフを確認。`SmolLM2-135M` は `amp=95` では全語彙 Top-1 `0%`（4 択 argmax `87.5%`）。 |
| **Track 2.1: 適応型 Erdős–Rényi 連結性サンプラ** | `run_cycle3_zerorail_and_3var_s2.py`, [`common_semantic_ir.py`](../../experiments/model_semantic_ir/common_semantic_ir.py), [`common_semantic_ir.rs`](../../experiments/bidirectional_compiler/src/common_semantic_ir.rs) | ラベルゼロの代数的連結性（`min_half_lcc == 1.0`, Fiedler 固有値 $\lambda_2(L_{\text{norm}}) \ge 0.05$）監視により、`Qwen2.5-0.5B` は **`n_fit = 288`** で自動的に連結相へ到達・合格（純度 `1.000`, `cut=0.916`, `split_half=1.000`, Rust 受理）。 | `GPT-2 Small`（`L8 END`）は **`n_fit = 384`** で完全連結（`min_hf2 = 0.325`）に達しても `cut = 0.648 < 0.70` で依然隔離（Python/Rust 両拒否）。連結不足ではなく表現純度欠陥であることを確定。 |
| **Track 2.2: 3 変数（$2^3=8$ 状態）多部位ブラインド分離＆6×6 双直交リンク（`T112` / `CE29`）** | 同上（64 訓練 / 32 未見・未見名詞 `tea`/`email`・chance `12.5%`） | `Qwen2.5-0.5B` で全 3 変数を **100% ブラインド**発見（`L13 RARE_DUP_2`：`V1=100%`, `V2=100%`；多部位 `L13 ITEM_POS`/`L13 END`：`V3=100%`；全夾角 `89.6°–90.0°`）。`6×6` 双直交基底で 3 モジュール並列リンクが全 $3!=6$ 置換可換（最大差 $\le 3.8\times 10^{-5}$）・独立アンリンク **`0.0`**・`gpt2 → qwen2.5`（Zero-Rail）で未見 8 状態並列 **`100.0% (32/32)`**・`ΔPPL = +0.000513`、8 状態連言全語彙 Top-1 **`81.25% (26/32)`**・`ΔPPL = 0.0`。 | 単一部位 `L13 RARE_DUP_2` の `V3` は因果マスク＋`CE29` で **`50.0%`**、`L19 END` は後期層雑音で **`75.0%`** へ劣化。`GPT-2` 標的は 8 状態並列 `78.12%`（クロストーク `38.7×` 削減・`ΔPPL=0.0`）に対し連言 8 状態 `43.75%`（Top-1 `9.38%`）；`SmolLM2-135M` は並列 `43.75%`（`3.5×` chance）・連言 `15.62%`。 |
| **Track 2.3: 3 値カテゴリ変数（$k=3$）ブラインド発見＆移植** | 同上（48 訓練 12 名詞 / 24 未見 `tea`/`email`/`clock`・chance `33.3%`） | `L13 ITEM_POS`（`Qwen2.5` `91.67%`）・`L8 ITEM_POS`（`GPT-2` `100.0%`）で 100% ブラインド 2D-PCA クラスタリング。`gpt2 → qwen2.5`（Zero-Rail）で未見 3 名詞 **3 択 `83.33% (20/24)`**・全語彙 Top-1 **`66.67% (16/24)`**・`ΔPPL = 0.0`。 | `qwen2.5 → gpt2` は未見 3 名詞で **`33.33%`（chance）**に留まる。`GPT-2`（124M）の最終層 `L11 END (" to")` では先行目的語名詞の 3 値意味分類情報が保持されない「標的層情報保持ボトルネック」を確認。 |
| **Track 3: VarPro 構造ソルバ（`T110`）＋Rust 多出力 $m \ge 2$・深さ 3 Verified-iWSP** | [`looped_transformer.rs`](../../experiments/bidirectional_compiler/src/looped_transformer.rs), [`run_cycle3_structural_cegis.py`](../../experiments/model_semantic_ir/run_cycle3_structural_cegis.py), [`observations_cycle3_structural_cegis_local.json`](../../experiments/model_semantic_ir/observations_cycle3_structural_cegis_local.json) | 凍結 `7B T9` 因果リプレイでブラックボックス失敗（`ub=1.9004`）を VarPro が **11D → 2D 節点＋5D 閉形式最小二乗**へ縮約し **`ub = 4.43e-14`・`79 ms`（`42×` 高速）**で厳密解決。14 課題（深さ 3 `T13`・2 出力 `T14` 追加）× 2 モデル × 2 アーム＝ **56 実測試行（`llm_error=0`・偽合格 `0`）**で `gemma3:4b` `11/14 → 12/14 (85.7%)`（ソルバ `2.06×` 高速）・`qwen2.5-coder:7b` `12/14 → 13/14 (92.9%)`、`T13`・`T14`（`ub=0.0`, `44–45 ms`）を両モデルで連続認証。 | `qwen2.5-coder:7b T2` は両アームとも LLM の構造不備で失敗（VarPro が不正構造の救済に計 `15.9s` を消費）。`gemma3:4b T4/T11` も 4B 構文・3D 構造限界により両アーム不合格。 |

---

## 2. Lean 4 第 3 サイクル形式化（`Cycle3Theory.lean`：全 145/145 宣言）

[`experiments/formal_verification/NeruneVerify/Cycle3Theory.lean`](../../experiments/formal_verification/NeruneVerify/Cycle3Theory.lean) に 4 定理（`T109`–`T112`）と 2 普遍反例（`CE28`・`CE29`）を追加し、`mathlib4` 非依存の Lean 4（`v4.36.0`）カーネルで `sorryAx`・独自公理ゼロを確認した（[`observations_formal_v0.json`](../../experiments/formal_verification/observations_formal_v0.json)：116 定理 + 29 反例 = **145/145 宣言**）。

| 識別子 | 分類 | 機械検査した主張・反例構造 |
| --- | --- | --- |
| **`T109`** | 定理 | **HI-SISM 反平行 ReLU 残差健全性**: 対向方向単位 $-(s \cdot z_{\text{ref}}) + r$ に対し $\lvert \operatorname{ReLU}(-(s z_{\text{ref}}) + r) - s(\operatorname{ReLU}(z_{\text{ref}}) - z_{\text{ref}}) \rvert \le \lvert r \rvert$。Cycle 2 で実装した反平行 SISM 結合の形式的基盤を閉じる。 |
| **`T110`** | 定理 | **VarPro 活性集合アフィン消去の厳密性**: 1 層 CPWL の内部節点・活性符号を固定したとき、外層重み・バイアスは活性特徴ベクトルに対する厳密な線形最小二乗問題へ帰着し、最適重み探索を非線形節点空間のみへ次元縮約できる。 |
| **`T111`** | 定理 | **多分岐 SwiGLU 負の錐マージン収縮＋Two-Layer Zero-Rail 乗法消去**: 負の錐内の入力 $x$（$x \cdot w_{\text{dom}} \le -m < 0$）と状態摂動 $\lvert \Delta \rvert \le \eta m$（$\eta < 1$）に対し、任意の正ノルムスパイク $s \ge 1$ で $s(x \cdot w_{\text{dom}} + \Delta) \le -s(1-\eta)m \le -(1-\eta)m < 0$ と負裾がさらに収縮する。さらに上流 Zero-Rail が OOD で $0$ を出力する二層構成では $g \cdot 0 = 0$ の乗法消去が成り立つ。 |
| **`T112`** | 定理 | **逐次直交デフレーションの他因子不変性**: 正規直交軸 $u_1 \perp u_2$ に対し、射影除去 $P_{u_1}^\perp h = h - \langle h, u_1 \rangle u_1$ は第 1 因子座標を厳密に $0$ へ消去しつつ第 2 因子座標 $\langle P_{u_1}^\perp h, u_2 \rangle = \langle h, u_2 \rangle$ を無歪み保存する。 |
| **`CE28`** | 反例（`F2`） | **単層錐拡大 OOD 漏洩 vs 二層 Zero-Rail**: 状態分離のために錐を拡大した単層ゲートは OOD 負の錐外へ飛び出し $\operatorname{ReLU}(-2 + 3) = 1 > 0$ の偽発火を起こす一方、二層乗法 Zero-Rail では $1 \cdot 0 = 0$ で完全に阻止される。 |
| **`CE29`** | 反例（`F3`） | **無関係分散によるブラインド PC1 支配**: 直交する無関係テンプレート分散 $9$ が目的因子の分散 $1$ を上回ると、無監督デフレーション後の PC1 は無関係軸へロックされ目的変数の分割純度が $2/4 = 50\%$ へ崩壊する。 |

全 29 反例は [`counterexample_taxonomy.json`](../../experiments/formal_verification/counterexample_taxonomy.json) の 5 構造ファミリー（`F1`–`F5`）に一意分類され、`test_counterexample_taxonomy.py` で完全一致を検証している。

---

## 3. Track 1：Two-Layer Zero-Rail による SwiGLU OOD 散文障壁の突破（`T111` / `CE28`）

### 3.1 機構：なぜ単層無バイアス SwiGLU は 4 状態で `CE28` に突き当たるのか

Cycle 2（PR #16）の逆方向移植 `GPT-2 Small → Qwen2.5-0.5B` では、単層 `L23` の無バイアス SwiGLU ユニット $\operatorname{SiLU}(x \cdot w_{\text{gate}}) \cdot (x \cdot w_{\text{up}})$ が 4 状態を分離するため $w_{\text{gate}} \propto w_{\text{dom}} + a_1 s_1 w_1 + a_2 s_2 w_2$ と状態軸を大きく加算する必要があり、さらに $w_{\text{up}}$ が自然散文に非直交なドメイン平均ベクトルであった。その結果、未見散文 `OOD_EN_PROSE` 上で負の錐を破って発火し、並列 `+2.4302`・連言 `+0.6943` の PPL 劣化と `5×` ノルムスパイクでの残差爆発（`27.3–29.4`）を招いた（`CE28`）。

Cycle 3 では、**読み取り専用ベース重み・無バイアス斉次 SwiGLU のまま**、以下の **Two-Layer Zero-Rail 乗法ドメインゲート（`L_{last-1} → L_{last}`）**を構成した（評価対象 `OOD_EN_PROSE` と `INVARIANCE_EVAL_PROMPTS` は校正に一切使用しない厳格ゼロリーク条件；校正負例には両者と完全に語彙・主題が非重複な 16 文の一般英文散文バンク `CYCLE3_PROSE_CALIB_NEGATIVES` を追加）：

1. **上流狭域ドメインゲート層（`L_{last-1}`, +1 ユニットのみ）**: 状態軸を一切混ぜない純ドメイン分離方向 $w_{\text{dom}}^{(L-1)}$ でゲートし、下流 `ln2[L_last]` の校正散文最小特異ベクトル（自然散文の零空間方向）$r_{\text{rail}}$ へ振幅 $\beta_{\text{rail}}$ を書き込む。すべての未見 OOD 散文トークンで `L_{last-1}` 単体の発火は `0.0`（`ΔPPL = 0.00000000`）となる。
2. **下流二重ゼロ状態読出層（`L_{last}`, $K$ ユニット, 双直交書込）**:
   - **乗法 Zero-Rail（`w_up`）**: 校正散文共分散 $\Sigma_{\text{neg}}$ で白色化した上流レイル注入方向 $w_{\text{rail}} \propto (\Sigma_{\text{neg}} + 10^{-4} I)^{-1} \overline{\Delta h}_{\text{rail}}$ を $w_{\text{up}}$ に設定し、OOD 散文では $x \cdot w_{\text{up}} \approx 0$ による乗法消去（`T111`）を効かせる。
   - **深化負の錐ゲート（`w_gate`）**: 上流レイルがドメイン内活性化を自然散文空間から直交方向へ引き離すことで、下流 $w_{\text{dom}}^{(L)}$ の校正負例マージンが単層比で約 2 倍深くなる（`neg_dom_max = -0.2070`）。この深い負の錐内部で `T111` 安全上限 $\eta = 0.72$ を厳守して $w_{\text{gate}}$ を構成する。

### 3.2 実測対照表（Exact Cycle 2 ベンチマーク：40 訓練 / 16 未見 / `OOD_EN_PROSE` / $I$）

| 標的モデル | アーキテクチャ（Read-Only・無バイアス SwiGLU） | 追加パラ | 並列 4 状態 未見精度 | 並列 OOD `ΔPPL` | 連言 4 状態 argmax / **全語彙 Top-1** | 連言 OOD `ΔPPL` | 不変集合 $I$ 反転 / 最大 L1 | `5×` スパイク最大残差（並列 / 連言） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen2.5-0.5B`**<br>（Base PPL `55.4191`） | Cycle 2 単層拡大錐ベースライン（`L23`） | 10,752 | `100.0%` | **`+2.430208`** (超過) | `100.0%` / `100.0%` | **`+0.694272`** (超過) | `0/6` / `0.0628` | `29.4386` / `27.3217` |
| | 単層厳格 `T111`＋拡張負例（`L23` 対照） | 10,752 | `100.0%` | `0.000000` | **`50.0%` / `50.0%`** (`CE28`) | `0.000000` | `0/6` / `0.0000` | `0.0` / `0.0` |
| | **Cycle 3 Two-Layer Zero-Rail（`L22→L23`）** | **13,440** | **`100.0%`** | **`+0.000001`** (**`2.43M×` 削減**) | **`100.0%` / `100.0%`** | **`0.000000`** | **`0/6` / `0.0000`** | **`0.0` / `0.0`** |
| **`SmolLM2-135M`**<br>（Base PPL `65.6213`） | Cycle 2 単層拡大錐ベースライン（`L29`） | 6,912 | `50.0%` (`gen=100%`) | `-0.005312` | `43.75%` / `0.0%` | `-0.006298` | `0/6` / `5.9e-5` | `8.7e-7` / `6.9e-7` |
| | 単層厳格 `T111`＋拡張負例（`L29` 対照） | 6,912 | `50.0%` (`gen=87.5%`) | `-0.000001` | `62.50%` / `0.0%` | `0.000000` | `0/6` / `1.0e-6` | `0.0` / `0.0` |
| | **Cycle 3 Two-Layer Zero-Rail（`L28→L29`）** | **8,640** | **`62.5%`** (`gen=100%`) | **`+0.000022`** | **`87.50%`** (`2×` 向上) / `0.0%` | **`+0.000003`** | **`0/6` / `4.4e-5`** | **`0.0` / `0.0`** |

**重要な科学的含意**: 単層厳格 `T111` 対照群は拡張負例を用いても `Qwen2.5` 連言 4 状態が `50.0%` へ崩落した。すなわち OOD 突破は単なる校正負例の増加ではなく、**上流狭域 Zero-Rail によるドメイン分離と下流状態読出の二層分離（`T111`）が本質的**であることが厳密対照で示された。両モデルとも可逆アンリンク誤差は厳密 **`0.0`**、並列順序可換性誤差は $\le 7.6\times 10^{-6}$ である。

---

## 4. Track 2：適応型 Erdős–Rényi 連結性・3 変数（$2^3=8$ 状態）・3 値（$k=3$）ブラインド S2 合成

### 4.1 適応型 Erdős–Rényi グラフ連結性サンプラ（Track 2.1）

Cycle 2 の `n_fit = 96` 偽隔離の原因（$N=40$ ノードの 50/50 分割半グラフが Erdős–Rényi 連結閾値未満で孤立ノードを生む現象）を解消するため、完全ラベルゼロの代数的連結性モニタ（全グラフおよび 5 回 50/50 分割の全半グラフで最大連結成分比 `lcc_frac == 1.0` かつ正規化ラプラシアン Fiedler 固有値 $\lambda_2(L_{\text{norm}}) \ge 0.05$）を実装し、`n_fit = 64 → 384` を自動掃引した。

| モデル（抽出部位） | 初期 `n_fit=64`（`min_hlcc` / $\lambda_2$ / `sh`） | 疎領域 `n_fit=96`（`min_hlcc` / $\lambda_2$ / `sh`） | 自動選択 `n_fit` | 選択時の連結性（`min_hlcc` / $\lambda_2$） | ラベルフリーゲート（`cut` / `sh` / 判定） | 開封純度 | Pure Rust `verify-s2`（`claims_transfer_ready=true`） |
| --- | --- | --- | ---: | --- | --- | ---: | --- |
| **`Qwen2.5-0.5B`** (`L13 RARE_DUP_2`) | `0.250` / `0.000` / `0.765` | `0.675` / `0.000` / `0.755` | **`288`** | `1.000` / **`0.261`** (`True`) | `0.916` / `1.000` / **PASS** | **`1.000`** | **受理（`valid=true`）** |
| **`GPT-2 Small`** (`L8 END`) | `0.250` / `0.000` / `0.570` | `0.475` / `0.000` / `0.555` | **`384`** | `1.000` / **`0.325`** (`True`) | `0.648` / `0.855` / **QUARANTINE** | `0.875` | **拒否（`REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`）** |

`Qwen2.5` は自動的に疎グラフ領域を脱出して純度 `1.000` で合格する一方、`GPT-2 Small` は完全連結（$\lambda_2 = 0.325$）へ到達しても `causal_cut_score = 0.648 < 0.70` で隔離され続ける。これにより、`GPT-2 L8 END` の低純度問題はサンプル不足ではなく**自然表現の純度境界**であることが証明された。

### 4.2 3 変数（$2^3=8$ 状態）多部位ブラインド分離（`T112` / `CE29`）＆6×6 双直交リンク（Track 2.2）

4 テンプレート × 2 名前対 × 8 状態（`V1=IO_POSITION`, `V2=SUBJECT_GENDER`, `V3=ITEM_CATEGORY`〔飲食物 `drink/coffee/juice/soup` vs 文書 `letter/report/memo/note`〕）の厳密均衡 64 訓練文と、**未見 2 テンプレート × 未見 4 異性名前対 × 未見名詞 `tea`/`email`** の 32 テスト文（8 状態 chance = **`12.5%`**）で検証した。

- **多部位 100% ブラインド発見（`Qwen2.5-0.5B`）**:
  - `L13 RARE_DUP_2` Step 1（符号付き因果グラフ）: **`V1 = IO_POSITION` 純度 `100.0% (64/64)`**（`cut=0.959`, `split_half=0.994`）。
  - `L13 RARE_DUP_2` Step 2（`T112` 直交デフレーション後の無監督 PC1）: **`V2 = SUBJECT_GENDER` 純度 `100.0% (64/64)`**（`split_half=0.900`, 夾角 `90.00°`）。
  - `L13 RARE_DUP_2` Step 3（単一部位での `V3` 試行 — 正直な `CE29`＋因果マスク境界）: **`50.0%`**。目的語名詞 `{item}` は `RARE_DUP_2` より後方に出現するため因果マスクにより観測不可能であり、第 3 主成分は無関係テンプレート分散（`CE29`）に支配される。
  - **多部位ブラインド発見（`L13 ITEM_POS (END-1)` および `L13 END`）**: いずれも無監督 PC1 で **`V3 = ITEM_CATEGORY` 純度 `100.0% (64/64)`**（`split_half = 1.000`, `sv_ratio = 1.467 / 1.163`, 3 軸間の夾角は `90.00° / 89.94° / 89.60°`）。対照として後期層 `L19 END` では次トークン予測表現との混在により **`75.0%`**（`split_half=0.794`）へ劣化し、`CE29` 境界が実モデル上で確認された。
- **3 モジュール並列リンク（`Module_POS ⊕ Module_GENDER ⊕ Module_CATEGORY`）＆8 状態連言読出（3 異種標的、Python＋Pure Rust `parallel_3var` 契約全合格）**:

| 移植方向（6 出力トークン：`alpha/beta`, `gamma/delta`, `red/blue`） | Naive 生埋込 8 状態並列（最大クロストーク） | **6×6 双直交 8 状態並列**（最大クロストーク・削減倍率） | 各単一変数 vs 3 合成精度（`POS / GEN / CAT`） | 全 $3!=6$ 置換可換最大差 / アンリンク | 並列 OOD `ΔPPL` | 8 状態連言 argmax / 全語彙 Top-1（OOD `ΔPPL`） |
| --- | --- | --- | --- | --- | ---: | --- |
| **`gpt2_small → qwen2.5_0.5b`**<br>（Two-Layer Zero-Rail `L22→L23`） | `68.75%` (`10.172`) | **`100.0% (32/32)`** (`1.020`, `10.0×`) | `100% / 100% / 100%`（劣化 `0%`） | `1.14e-5` / **`0.0`** | **`+0.000513`** | **`81.25%` / `81.25%`** (`0.000000`) |
| **`qwen2.5_0.5b → gpt2_small`**<br>（全 3 変数 100% ブラインド・GELU `L11`） | `65.62%` (`12.007`) | **`78.12% (25/32)`** (`0.310`, **`38.7×`**) | `84.4% / 87.5% / 100%`（劣化 `0%`） | `3.82e-5` / **`0.0`** | **`0.000000`** | `43.75%` / `9.38%` (`0.000000`) |
| **`qwen2.5_0.5b → smollm2_135m`**<br>（全 3 変数 100% ブラインド・Zero-Rail `L28→L29`） | `18.75%` (`3.523`) | **`43.75% (14/32)`** (`0.051`, **`69.0×`**) | `90.6% / 65.6% / 62.5%`（劣化 `0%`） | `4.77e-6` / **`0.0`** | **`-0.000001`** | `15.62%` / `0.0%` (`0.000000`) |

**全 3 標的モデルで共通に確認された構造則**:
1. $6 \times 6$ 双直交出力基底により、単一モジュール精度から 3 モジュール同時並列リンクへの**合成劣化が 3 モデルすべてで厳密 `0.0%`**（クロストーク `10.0×`〜`69.0×` 削減）。
2. $3! = 6$ 通りのリンク順置換すべてでロジット最大差 $\le 3.8\times 10^{-5}$、全解除および任意部分集合解除が厳密 `0.0`、不変集合 $I$ 反転 `0/6`、全 3 本の `parallel_3var` 契約を Python・Pure Rust（`common_semantic_ir_tests`: 全 **24/24** 記録済み契約照合）で独立認証。

### 4.3 3 値カテゴリ変数（$k=3$）のブラインド発見と標的層情報保持ボトルネック（Track 2.3）

3 クラス（`0: Food/Drink`, `1: Document/Message`, `2: Tool/Hardware`；訓練 12 名詞 48 文、未見 3 名詞 `tea`/`email`/`clock` 24 文、chance `33.3%`）に対し、無監督 2D-PCA クラスタリングを適用した。

- **100% ブラインド発見**: `Qwen2.5-0.5B` (`L13 ITEM_POS`) で純度 **`91.67% (44/48)`**、`GPT-2 Small` (`L8 ITEM_POS`) で純度 **`100.0% (48/48)`**（`split_half = 0.950`）。署名付き $k=3$ S2 契約は Python・Pure Rust 両方で合格。
- **異種モデル間 3 分岐移植（未見名詞 `tea`/`email`/`clock`）**:
  - **`gpt2_small → qwen2.5_0.5b`（Zero-Rail `L22→L23`）**: **3 択 `83.33% (20/24)`**・全語彙 Top-1 **`66.67% (16/24)`**・不変集合 `0/6`・**`OOD ΔPPL = 0.000000`**・アンリンク `0.0`。
  - **`qwen2.5_0.5b → gpt2_small`（正直な否定的境界）**: **3 択 `33.33% (8/24 = chance)`**・Top-1 `16.67%`（`OOD ΔPPL = 0.0`）。`GPT-2` 自身は `L8 ITEM_POS` で 12 名詞を 100% 分離しているにもかかわらず、最終層最終トークン `L11 END (" to")` 時点では次トークン人名予測に特化して 3 値目的語カテゴリ情報を十分に保持しないため、下流 `L11` 追加読出ユニットが未見 3 名詞を分離できない。この「標的層情報保持ボトルネック」は 3 変数 8 状態連言（`GPT-2 43.75%` vs `Qwen2.5 81.25%`）とも一貫する。

---

## 5. Track 3：VarPro 活性集合構造ソルバ（`T110`）＋Rust 多出力 $m \ge 2$・深さ 3 Verified-iWSP

### 5.1 拡張内容（PR #18）

- **Rust 多出力（$m \ge 2$）＆深さ 3 Verified-iWSP**: [`src/looped_transformer.rs`](../../experiments/bidirectional_compiler/src/looped_transformer.rs) と [`src/bin/nerune_neir.rs`](../../experiments/bidirectional_compiler/src/bin/nerune_neir.rs) の `--spec-fn` / `--cand-fn` にカンマ区切り多出力関数列（`compile_multi_output_hir_to_deep_mlp` 経由）を実装し、`T106` 単出力単純化フォールバックを `output_dim == 1` に限定した（回帰テスト `test_cycle3_multi_output_and_depth3_verified_iwsp_cli` を含む全 Rust release テスト合格）。
- **VarPro 活性集合構造ソルバ（`T110`）**: [`run_cycle3_structural_cegis.py`](../../experiments/model_semantic_ir/run_cycle3_structural_cegis.py) に、隠れターゲット式を一切受け取らない厳格反リーク設計の 2 層ソルバを実装した。Tier 1（深さ 1 CPWL）では `ParameterizedCanonical` が保存した各ヒンジの節点比のみを低次元非線形空間に残し、外層アフィン重み・バイアスと常時活性キャリアを閉形式最小二乗（`np.linalg.lstsq`）で厳密消去する（`T110`）。Tier 2（深さ $\ge 2$・ループ）は多始点構造ポリッシュ、多出力（$m \ge 2$）は出力別 VarPro 分解を行う。
- **14 課題ベンチマーク（`T1`–`T14`）**: Cycle 2 の 12 課題（`T1`–`T12`）に、**`T13_depth3_nested_composition`**（深さ 3 入れ子 ReLU 合成）および **`T14_2d_multi_output_routing`**（2 入力 2 出力ベクトル関数）を追加した。

### 5.2 凍結 `7B T9` 因果リプレイ＆56 試行実 LLM 対照実験（RTX 3070, `llm_error = 0`, 偽合格 `0`）

1. **決定論的因果リプレイ（Cycle 2 凍結 `qwen2.5-coder:7b` `T9` Turn-1 候補、`a=2.0, b=2.0`, 11 パラメータ）**:
   - `arm5_two_tier_blackbox`: `accepted = False`（誤差 `0.0188` 停滞, `ub = 1.9004`, `3,331 ms`）
   - **`arm6_two_tier_varpro_structural`**: **`accepted = True`**（11 次元 → **2 次元節点＋5 次元線形消去**、連続上界 **`ub = 4.43e-14`**, **`78.98 ms`**, **`42.2×` 高速化**）
2. **ライブ 56 試行アブレーション（2 モデル × 2 アーム × 14 課題、各モデル事前ウォームアップ付き、`llm_error = 0`）**:

| モデル（RTX 3070） | アーム | 全 14 課題 連続認証合格 | 偽合格 | `T9` (2D L1) | `T12` (深さ 2) | **`T13` (深さ 3)** | **`T14` (2 出力)** | 合計 LLM 時間 | 合計ソルバ時間 |
| --- | --- | ---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **`gemma3:4b`** | `arm5_two_tier_blackbox` | `11/14 (78.6%)` | `0` | PASS | PASS | PASS | FAIL | `86.69 s` | `1.945 s` |
| | **`arm6_two_tier_varpro_structural`** | **`12/14 (85.7%)`** | **`0`** | **PASS** (`23.9 ms`, `4.4e-14`) | **PASS** | **PASS** (`74.2 ms`) | **PASS** (`45.3 ms`, **`ub=0.0`**) | **`73.36 s`** | **`0.943 s`** (`2.06×` 高速) |
| **`qwen2.5-coder:7b`** | `arm5_two_tier_blackbox` | `12/14 (85.7%)` | `0` | PASS | PASS | PASS | FAIL | `80.45 s` | `15.182 s` |
| | **`arm6_two_tier_varpro_structural`** | **`13/14 (92.9%)`** | **`0`** | **PASS** (`24.7 ms`, `4.4e-14`) | **PASS** | **PASS** (`67.2 ms`) | **PASS** (`44.5 ms`, **`ub=0.0`**) | **`55.59 s`** | `19.415 s` |

個別課題の高速化例（`gemma3:4b` `arm5 → arm6`）: `T1` `492.8 → 17.0 ms`（`28.9×`・`ub=0.0`）、`T5` `245.7 → 3.75 ms`（`65.5×`・`ub=0.0`）、`T8` `232.3 → 7.07 ms`（`32.9×`）、`T9` `99.4 → 23.9 ms`（`4.2×`・上界精度 `6×10^6×` 改善）。

**正直な残存境界（過大主張の回避）**:
- `qwen2.5-coder:7b` の `T2_hinge_bias_scale_repair` は両アームとも不合格。LLM がヒンジ構造の欠落した候補を出力し続け、VarPro が不正構造の 6 ターンすべてを探索したため合計ソルバ時間（`19.4s` 中 `15.9s` が `T2`）が増大した。構造ソルバは「正しい区分線形トポロジ上のパラメータ最適化」を劇的に解決するが、LLM 側の構造欠陥自体は修復できない。
- `gemma3:4b` の `T4`（deadzone 構文失敗）および `T11`（3D 構造失敗）も両アームで不合格のまま残った。

---

## 6. 再現手順と検証コマンド

```powershell
# 1. Lean 4 全 145/145 宣言ビルド・公理監査（sorryAx / 独自公理ゼロ）
py -3 experiments/formal_verification/run_audit.py

# 2. Pure Rust 双方向コンパイラ・多出力/深さ 3 Verified-iWSP・全 24 本 S2 契約クロス言語検証
cargo test --release --manifest-path experiments/bidirectional_compiler/Cargo.toml

# 3. Python 全オフライン単体テスト（Cycle 3 Track 1+2・Track 3・Paletta/Luve 証拠台帳・反例分類含む）
py -3 -m unittest discover -s experiments/model_semantic_ir -p "test_*.py"

# 4. Track 1 + Track 2 実チェックポイント再実行（純粋 NumPy CPU, PyTorch 不要）
py -3 experiments/model_semantic_ir/run_cycle3_zerorail_and_3var_s2.py

# 5. Track 3 実 LLM 56 試行アブレーション再実行（Ollama ローカル）
py -3 experiments/model_semantic_ir/run_cycle3_structural_cegis.py --models gemma3:4b,qwen2.5-coder:7b
```

未解決の証明義務（`OPEN-1`–`OPEN-6`：実 `cerune-lang` 操作的意味論結合・超越関数実数解析・IEEE-754 `FloatLib` 厳密丸め・4 経路普遍等価性・一般多層逆抽出標準形・UTF-8 精錬＆開語彙エンティティ低ランク転移）は引き続き未解決として明示維持する。
