# 研究範囲・実測結果・反例・先行研究との差分

本リポジトリで検証している内容、実測で確認できた範囲と反例、既知の数学的性質との切り分け、先行研究との差分をまとめています。

---

## 1. 実測で確認できた範囲

- 区分線形（ReLU）MLP の双方向コンパイラ検証において、任意深さ（$L \ge 1$）・多出力（$m \ge 1$）Cerune HIR ⇄ `DeepReLUMLP` ⇄ 再構築 Cerune Source の解析変換、Theorem T8 `f64` 安全マージン付き深層 Dead 鎖認証、連続領域差分検証器（Naive IBP / ReluDiff 型 Coupled Diff-IBP / Scale-Invariant Symbol Matching（SISM）付き Differential Zonotope＋BnB＋VeryDiff Margin Top-1）、および **Semantic IR 厳密等価単純化器**（`src/ir_simplify.rs` / `nerune-neir simplify`：実測 14B `T5` `141 → 22` パラメータ `6.41×` 縮約・隠れ対称性欠損 `97 → 0`・1-box SISM `34.3%` タイト化・Telgarsky 深さ 2 正直拒否）を実装・検証した（詳細: [双方向コンパイラ検証技術記事](articles/model-semantic-ir-bidirectional-verification.ja.md)、[M1–M5 科学研究サイクル統合記事](articles/semantic-ir-simplification-and-scientific-cycle.ja.md)）。また、Cerune ネイティブ検証モジュール（[`src/diff_verify.ceru`](../src/diff_verify.ceru)）および未改変 Paletta 6 経路暗号検証（`hir / mir / ssa / vm / saved-ir / saved-vm`, `paletta-record-v2`：`nerune-diff-verify` と `nerune-simplify-ce` の 2 ケース全合格）＋ Luve 互換読み取り専用証拠バンドルを確認した（[`examples/paletta/README.md`](../examples/paletta/README.md)、[`nerune-paletta-luve-evidence.ja.md`](specs/nerune-paletta-luve-evidence.ja.md)）。
- 深層 ReLU の局所識別可能性（`OPEN-5`）と零空間モデル編集・滑らか活性化／Read-Only `SwiGLU` オーバーレイ・Looped Transformer／Verified-iWSP の比較監査（R1〜R5）、実 LLM 連携 CEGIS 98 完了試行 A/B 実測、第 1 研究サイクル（M1–M5：反例 5 ファミリー分類 `counterexample_taxonomy.json`・予測反例 `CE23`–`CE26`・120 試行 4 アーム比較・異種モデル間 S2 移植）、さらに **第 2 研究サイクル（Cycle 2 Track A & Track B）** を実施した（詳細: [第 2 研究サイクル技術記事](articles/two-tier-ir-and-compositional-s2-transfer.ja.md)）。
  - **Cycle 2 Track A（PR #15）**: M3 `T9` の節点固定トレードオフを Lean 4 普遍反例 **`CE27`**（ミニマックス誤差 $\ge 1/3$）および `T107`–`T108` として形式化し、二層標準形 IR（`EvaluationCanonical` / `ParameterizedCanonical --preserve-knot-slots`）と **半球不変 SISM（HI-SISM, `T88 + T104`）** を実装した。12 課題（`T1`–`T10` + 3D `T11` + 不可約深さ 2 Telgarsky のこぎり波 `T12`）× 3 スケール（4B/7B/14B）＝ **72 実測試行**で連続認証合格率が **`27/36 (75.0%) → 33/36 (91.7%)`**・偽合格 **`0/33 (0.0%)`**、`T12` が **`0/3 → 3/3 (100%)`**、`T9` が **`0/3 → 2/3`** へ向上し、14B LLM 時間も `2.31×` 短縮した（一方 `7B T9` の 11 次元局所極小は正直な境界として記録）。
  - **Cycle 2 Track B（PR #16）**: 正解ラベル不要の **S2 自己監査純度ゲート（`REFUSE_S2_UNRELIABLE_BLIND_EXTRACTION_PURITY`）** を Python・Pure Rust（`nerune-neir verify-s2`）双方へ実装し、連結グラフ密度 `n_fit=200` で `Qwen2.5-0.5B`（純度 `1.000`, `cut=0.920`, `split_half=0.990`）を通過させつつ `GPT-2 Small`（純度 `0.825`, `cut=0.589`, `split_half=0.635`）を隔離した。さらに `Qwen2.5-0.5B` `L13 RARE_DUP_2` で `V1=IO_POSITION` 除去後の無監督 PC1 が `V2=SUBJECT_GENDER` を **100% ブラインド（`40/40`, 夾角 `89.41°`）**で発見することを実証し、最終正規化重み込みの **双直交出力基底 $W = R(R^\top R)^{-1}$** でギリシャ文字出力埋め込みクロストーク（最大 `14.18` ロジット, 余弦 `0.9437`）を **`27.3×`〜`322×`** 削減した。結果として完全ブラインド `Qwen2.5 → GPT-2` で未見 4 状態並列合成 **`100% (16/16)`**・`ΔPPL = 0.0`・4 状態連言 **`93.75%`**、逆方向 `GPT-2 → Qwen2.5` で並列・4 状態連言全語彙 Top-1 とも **`100% (16/16)`**（一方 OOD 散文 `+0.69〜+2.43` は多分岐 SwiGLU 境界）、`SmolLM2-135M` で `GENDER` 回復 `100%` vs `POS` `50%` 容量天井および共有出力チャネル衝突境界を確定した。
  - **Cycle 3（PR #18・PR #19）**: Cycle 2 の残存 3 境界を一括突破した（詳細: [第 3 研究サイクル統合記事](articles/cycle3-structural-cegis-zerorail-swiglu-and-3var-s2.ja.md)）。Lean 4 検証パッケージを **145/145 宣言**（116 定理・29 反例：`T109`–`T112`, `CE28`–`CE29`, `sorryAx`・独自公理ゼロ）へ拡張した上で、(1) **Track 1（Two-Layer Zero-Rail SwiGLU）**では上流狭域ドメインゲート `L22` → 下流二重ゼロ読出 `L23` により `GPT-2 → Qwen2.5-0.5B` の OOD `ΔPPL` を `+2.4302 → +0.000001`（`2.43M×` 削減）・`+0.6943 → 0.000000` へ抑え込みつつ並列 4 状態・連言 4 状態全語彙 Top-1 ともに **`100.0% (16/16)`**・`5×` ノルムスパイク残差 **`0.0`** を達成（単層厳格 `T111` は `j4=50%` に崩落し `CE28` を実証、`SmolLM2-135M` でも `j4` argmax `43.75%→87.5%`）、(2) **Track 2** では適応型 Erdős–Rényi 連結性サンプラで `Qwen2.5`（`n_fit=288` 合格）と `GPT-2`（`n_fit=384` 完全連結でも純度隔離）を自動分離し、3 変数（$2^3=8$ 状態）多部位 100% ブラインド分離＆`6×6` 双直交リンク（全 $3!=6$ 置換可換、`gpt2→qwen2.5` 並列 8 状態 `100% (32/32)`・連言全語彙 Top-1 `81.25%`・`ΔPPL ≈ 0`、Rust `parallel_3var` 含め全 24/24 S2 契約クロス検証）および 3 値 $k=3$ 移植（`gpt2→qwen2.5` `83.3%` vs `qwen2.5→gpt2` `33.3%` 標的層保持ボトルネック）を確定、(3) **Track 3** では Rust 多出力（$m \ge 2$）・深さ 3 Verified-iWSP と VarPro 活性集合構造ソルバ（`T110`）により凍結 `7B T9` 局所極小を **`ub=4.43e-14` (`79 ms`, `42×` 高速)** で厳密解決し、14 課題 56 試行（`llm_error=0`, 偽合格 `0`）で `gemma3:4b 12/14 (85.7%)`・`qwen2.5-coder:7b 13/14 (92.9%)`（深さ 3 `T13`・2 出力 `T14` 両モデル合格、一方 `7B T2` 構造欠陥を正直に記録）を達成した。
- 2 層 Causal Transformer（ランダム初期値学習）では、相関線形プローブだけでは暗記モデルと汎化モデルを区別できない一方、直交回転部分空間探索（DAS, Geiger et al. 2024）による交換介入では汎化モデルの未見異キー一致率が 98.4% に達し、暗記モデルは棄却されました。
- 88.7M 日本語 12 層 Transformer（`Nerune-89M-JA-v0.1.0` および `Multi-Turn-v0.1.0`）では、既存重みを変更せず未使用 FFN 枠と低読込エネルギーの残差部分空間（768 次元中 582 次元、固有値は非ゼロ）へ追加回路を配置し、非リンク入力での誤発火を抑えつつ特定トリガ応答と `<EOS>` 終端・ターン解除動作を確認しました（[88.7M 解剖・機能結合レポート](audits/nobunaga-89m-model-forensics-and-linking.ja.md)）。
- 4 系統の第三者公開学習済みモデル（`openai-community/gpt2`, `EleutherAI/pythia-160m`, `HuggingFaceTB/SmolLM2-135M`, `Qwen/Qwen2.5-0.5B`）を公式 Hugging Face `transformers` と数値照合（Tokenizer・Top-5 完全一致、最大ロジット差 `1.5e-4〜4.1e-3`）した上で同一プロトコルで検証し、以下を確認しました（[5 モデル横断監査レポート](audits/cross-architecture-audit-5models.ja.md)）：
  - 全 5 モデルで、Read-Only ベース重みへの 0 初期化未使用ユニット追加の推論等価性（最大ロジット差 `0.0`）が成立。
  - 全 4 第三者モデルで、活性化共分散 $\Sigma_{\text{act}}$ を併用して外れ値次元を除外すれば、2 次元除去時の長文 PPL 劣化をランダム直交以下（`ΔPPL = -0.02〜+0.35`）に抑えられ、中間層→最終層のバス線形分離（Gate 4）も成立。
  - RMSNorm + SwiGLU モデル（SmolLM2-135M / Qwen2.5-0.5B）では、FFN バイアスを足さないスケール不変な斉次射影ゲートにより 1 ユニット単層制御と長文 `ΔPPL = 0.0` が成立。
- 共通 Model Semantic IR（`nerune-common-semantic-ir-v1`）と保存オーバーレイ（`nerune-circuit-overlay-v1`）を実装し、元重み無改変・SHA-256 拘束のまま GPT-2 Small / Nerune 89M / Qwen2.5-0.5B の 3 モデルで動かせるオーバーレイと NEIR v2 サブグラフ出力を検証しました（[共通 Model Semantic IR レポート](specs/common-model-semantic-ir.ja.md)）。
- 基礎理論検証（柱 1〜4 統合版、[foundational-theory.ja.md](foundational-theory.ja.md)）として以下を定量検証・機械検査しました：
  - **柱 1（残差干渉・OOD 転移）**: 5 モデル上で 6 種部分空間抽出法 × $k=2..16$ を比較し、無制約リーマン幾何平均の GPT-2 $k \ge 4$ 外れ値反例（`+27.08`）を **2 段階制約付き打ち切り**（`+0.094`）で解消。コード断片のみで推定した $\Sigma_{\text{act}}$ の英語散文・数学・日本語散文への OOD 転移を確認。
  - **柱 2（正規化ヤコビアン・加算バイアス崩壊基準）**: 最終段正規化の 1 次ヤコビアン結合（$\rho=0.05$ で誤差 `0.4%〜7.3%`）および位置別 `ln2` ノルム比基準 $\kappa_t c_t > \tau$（SmolLM2 のみ位置 0 の 3 倍スパイクで `1.29 > 0.95` を超過）を確認。
  - **柱 3（ステートフルバス・BOS ゼロレールシンク・容量スケーリング）**: 線形 Value Softmax Attention の背景雑音増幅限界（バスラッチ雑音増幅補題）を特定し、**1 ヘッド多重化 BOS ゼロレール Attention Sink** により、Qwen2.5 日英 4 スキル同時搭載で正例 `4/4`・全 6 本の Hard Negative 14 ステップ衝突 **`0/6`**・不変集合 **`0/8`**・長文 `ΔPPL = +0.032`、GPT-2 3 スキル同時搭載で長文 **`ΔPPL = -0.020`**（同一人物 HN `0/6`・不変 `0/6`、ただし別人物 HN `2/6`・未見言い換え完全一致 `4/12`）を確認。また最終層 `ln2` 有効参加次元 $d_{\text{eff}}$（公称比 `0.3%〜1.7%`）と $K=1..30 \times N_{\text{neg}}=10..100$ の容量相転移を実測。
  - **柱 4（自然 vs 追加回路の内部差分・H2〜H9 意味論／合成則／多段推論／ブラインド自動発見監査・Lean 4 コア）**: GPT-2 / Qwen2.5 の同一モデル内で全層 FFN ノックアウトと Rank-1 交換応答による自然回路 vs 追加回路の識別境界を確定。さらに [H2〜H6b 意味論監査](audits/semantics-discovery-h2-to-h6.ja.md)（ブラインド囮罠・シフト不変 S2・自然 IOI）、[H7 意味合成則監査](audits/semantics-compositionality-h7.ja.md)（自然 2 変数 `POS ⊥ GENDER` の並列合成および自然→追加ハイブリッド合成）、[H8 多段推論合成監査](audits/semantics-multihop-h8.ja.md)（知識 2-hop 中立国ブリッジ・開語彙低ランク転移反例・文脈内深さ境界）、[H9・H9b・H10 ブラインド自動発見監査](audits/semantics-blind-discovery-h9.ja.md)（H9/H9b の異長 5 テンプレート 2 軸分離・Stage 1b 低ランク検証・Rayleigh 選択 PCA 未見転移〔GPT-2 `Top-1 0.667` / Qwen2.5 `pair 0.792`〕に加え、H10 の反復トークン不要な自由形式コーパスからの `MAX_IDF` 100% 位置特定・新規合成反転による $f(x)/g/$読出 3 領域分離・異表層等価クラスタリング 100%・Qwen2.5 `L4` Hop-1 統合層自動特定・未見 4 エンティティ＆第 5 テンプレート `1.000` 転移と自動 `open_vocab_entity_bridge` 署名付き S2 契約検証）を確認。柱 1〜4 の代数的上界と反例 17 本を Lean 4（`FoundationalBounds.lean`、`sorryAx`・独自公理ゼロ）で機械検査。

---

## 2. 確認された反例と限界

- 定義域内（ID）で不活性と判定したユニットが定義域外（OOD）で再発火する反例、および安全マージンなしの `f64` 丸めによる誤判定。
- Pre-Norm の LayerNorm（$\varepsilon > 0$）および最終段正規化（`ln_f` / RMSNorm）を通る座標間結合により、残差空間で直交していても発火時に他語彙へ波及する現象（例: GPT-2 Small で非ターゲット平均シフト `6.7〜74.6`、語彙非直交由来の線形シフトは最終段 LN なしの 89M でも平均 `1.75` 発生）。
- 多層 Causal Transformer の中間層への局所編集が、下流 Attention を通じて未来トークン位置へ波及する現象（過去位置は因果マスクにより保護）。
- 第三者モデル 4 種すべてに強い外れ値次元（残差活性化上位 2 次元で `96.0%〜99.83%` 占有）が存在するため、無引数 LN（89M）で成立した「重み行列のみからの最小固有空間抽出」は第三者モデルで破綻する（2 次元除去で GPT-2 `+1,090` / Pythia `+8,527` / SmolLM2 `+2,007` / Qwen2.5 `+14.1` PPL 悪化）。
- 活性化関数の負領域裾は `ReLU` ($z \le 0$) / `GELU` (`f32` $z \le -6$) / `SiLU` (`f32` $z \le -100$) と大きく異なり、ReLU 前提のナイーブ移植は GELU モデルで崩壊する（GPT-2 一致率 `25%`, PPL `22,008`）。また RMSNorm モデル（SmolLM2-135M）で固定加算バイアスを SwiGLU へ足すと BOS/sink トークンの大ノルムで誤発火し長文 PPL が `+972.35` 崩壊する。
- 言い換え耐性監査（[言い換え耐性監査レポート](audits/paraphrase-generalization-audit.ja.md)）では、単一プロトタイプ円錐は未見言い換えに対して 89M `0/12`・GPT-2 `7/12` と弱く、対照負例付き Ridge 飽和ランプへ切り替えると 89M `9/12`・GPT-2 `11/12`（一般 $I$ 逆転 `0/10`・$\Delta\text{PPL}=0.0$）へ改善した一方、同一エンティティ別質問の誤発火（GPT-2 `1/6`, 89M `2/6`）・形式変更言い換え（`0/6〜1/6`）・Step 1 以降のプレフィックスドリフトは未解決。
- 多トークン生成の途中ステップでの誤発火事例として、ステートレス `L23` のみの Qwen2.5-0.5B オーバーレイで Step 0 は `0.0` ながら 6 ステップ目の共通数字 `"1"` 上で `"徳川家康は、161"` が `"158"` へ書き換わる現象を確認した（この衝突は 1 ヘッド多重化 BOS ゼロレールシンク付きステートフルオーバーレイで `0/6` へ解消済み）。一方、89M マルチターンで前ターンの長文反復後に検出器が不発となる現象は依然未解決である。
- 一般の多層（$L \ge 2$）ネットワークに対する標準形逆抽出や、密なベース重みからの高レベル意味（S2）の一意抽出は未解決（逆変換では B1 計算グラフ復元と B4 高レベル意味抽出を分離し、密重みへの S2 抽出は明示拒否）。また H2〜H6 実測監査でも、(a) 2 層 Hydra 冗長化による単一ノックアウト構造（`S1_KO`）の崩壊（AUROC `0.167`）、(b) GPT-2 `ln_f` 共通モードシフトによる生ロジット S2 の劣化（`0.667` → シフト不変確率差分で `1.000` へ解消）、(c) Qwen2.5-0.5B の自然 IOI 回路における単一層・最終トークン全次元置換の頭打ち（`L19` 全 896 次元置換でも IIA `0.500`、複数層＋上流 KV 位置への分散により単一部位では近似残差 $\rho > 0$ が不可避）を確認した。

---

## 3. 既知の性質と本リポジトリの役割の分離

- 既知の数学的・構造的性質: ReLU の置換・正スケーリング対称性、Attention の $GL(d)$ ゲージ不変性、区間演算（IBP）、Farkas の補題や Cauchy-Schwarz 不等式による非干渉条件、LayerNorm / RMSNorm の座標間結合などは既知の性質です。Lean 4 コードは新規数学定理の発見ではなく、これらが編集・結合条件の中で前提漏れなく噛み合うことと反例の構成を抽象順序体上で機械確認する目的で置いています。
- 抽象定理と実モデル保証の境界: Lean 4 で確認した性質は抽象モデル上の条件付き保証であり、`float32`/`float64` 丸め誤差、非ゼロ残留結合、外れ値次元や実データ分布といった実モデルの挙動までを直接証明するものではありません。実モデル側の挙動は有限テスト・事前凍結プロトコルによる実測として区別しています。
- 本リポジトリの具体的な実装・実験範囲: 既知の性質を組み合わせて、Cerune / Rust / Python 間で変換・監査・非破壊オーバーレイを実装し、独自 89M モデルおよび 4 系統の第三者公開モデル（GPT-2 / Pythia-160M / SmolLM2-135M / Qwen2.5-0.5B）上の成立条件・副作用・失敗境界を再現可能な形で記録しています。

---

## 4. 先行研究との具体的な差分

| 先行研究 | 共通点 | 差分・本リポジトリ側の制約 |
| --- | --- | --- |
| Tracr (Lindner et al., 2023) | プログラムから Transformer 重みを構成し正解回路を持つ点 | Tracr はモデル全体を人工構成する。Nerune は自然学習済みモデルの既存重みを変えずに追加枠へ人工回路を共存させるが、追加回路の統計分布は自然学習重みより不自然に疎になりやすい。 |
| InterpBench / SIIT (Gupta et al., 2024) | 既知の因果回路を評価基準にする点 | SIIT は勾配学習で埋め込むため重み分布が自然に近い。Nerune は勾配なしで着脱・3 群対照（ベース / 追加 / 無効化）を作れる反面、追加回路の局所配置が言い換えや途中デコードで限界を持つ。 |
| DAS / MIB / RAVEL (Geiger 2024, Huang 2024, Mueller 2025) | 因果介入一致率（IIA）で内部表現を検証する点 | これらは評価・局在手法側。Nerune はこれらを解析器・逆抽出の妥当性検証（B4）として用い、人工回路と自然学習回路の差分比較へ接続する。 |
| Talking Heads / Communication Map (Merullo 2024, Wang 2026) | 重み行列の低ランク結合からヘッド間通信空間を読む点 | Nerune は抽出した空き部分空間を追加回路の層間輸送路として 5 モデル横断で検証し、学習済み正規化＋外れ値次元を持つ第三者モデルでは重み単独ではなく活性化共分散 $\Sigma_{\text{act}}$ の併用が必須であることを示した。 |
| ReluDiff / VeryDiff (Paulsen 2020, Teuber 2025) | 2 つの NN 間の連続領域差分抽象解釈と Top-1 マージン認証 | Nerune は異幅・正スケーリング正規化を跨ぐ双方向往復翻訳検証向けに **Scale-Invariant Symbol Matching（SISM）** 付き Differential Zonotope を追加し、健全性（`T87`〜`T89`）を Lean 4 で機械化。 |
| AlphaEdit (Fang et al., ICLR 2025) | 既知保存キー $K_0$ の零空間射影による逐次編集の非破壊性 | AlphaEdit は追加パラメータゼロで $K_0$ を厳密保存する（`T91`）反面、未見直交 OOD キーへの線形漏洩（`CE19`）と $\operatorname{rank}(K_0) \to d$ の容量崖を持つ。Nerune Read-Only スロットは僅かな追加ゲート枠と引き換えに OOD 漏洩ゼロと着脱性を得る相補的関係にある。 |
| 深層 ReLU 識別可能性 (Bona-Pellissier 2022, Grigsby 2023) | $L \ge 2$ で隠れ対称性により重み一意性が崩れる点 | Nerune は One-Sided Jacobi SVD 監査と普遍反例 `CE18` を双方向コンパイラに統合し、重み構文一致ではなく連続領域差分検証・因果抽象へ認証軸を置く設計根拠とした。 |
