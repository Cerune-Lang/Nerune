# Model Semantic IR 研究設計（Issue #1）

## 1. 文書の位置づけとステータス

本書は、[Nerune Issue #1](https://github.com/Cerune-Lang/Nerune/issues/1) で提起した仮説「学習済みモデルの重みと機能の意味論・編集可能な中間表現（Model Semantic IR）の探索」について、研究目的、関連研究との位置づけ、および最小検証実験の設計を整理する文書です。

現在のステータス区分は次の表のとおりです。

| 区分 | 内容 |
| --- | --- |
| 現在の実装 | Phase 1（1隠れ層 MLP、IR v0）、Phase 2（IR v1：束正規化・Stage 1.5・死んだユニット再割当て・連続 3 編集・2 隠れ層 MLP）、および Phase 3（P3-1 高次元 $d=8,16,32$、P3-2 OOD 安全性、P3-3 多層編集部位比較、P3-4 横断統合と還元設計）を完了済み。 |
| 決定済みの方針 | 最初の検証は Cerune / Nerune 実装と切り離し、Python と既存数値計算エコシステム上の小規模 MLP で行う。2次元区分領域分類（タスクA）と2次元区分線形回帰（タスクB）を並走させ、解析的パッチ（Stage 1）と IR 制約付き最小変更ソルバ（Stage 2）の2段階構成で比較し、実験コードと観測記録は Cerune 本家と同じく `experiments/` 配下で管理する。 |
| 統合結果・還元設計 | 全実験を貫く 6 つの共通原理と、Quantelia / Nerune / Cerune への還元設計は [横断統合分析（P3-4）](model-semantic-ir-synthesis-p34.ja.md) にまとめた。 |
| 未決事項 | 非 ReLU（GELU / LayerNorm）、Attention / Transformer、ノイズ付き実データへの拡張優先度、および Quantelia / Nerune（Cerune 言語側）での実装着手タイミング。 |

本書の作成は、特定の中間表現仕様の採用や、Cerune 本体の言語仕様変更を決定するものではありません。原理的な成立範囲と限界を小規模実験で確かめることが先決です。

---

## 2. 研究目的と問題意識

### 2.1 中心的な仮説

勾配ベースの最適化によって得られたニューラルネットワークの重みは、人間にとっては単なる数値配列に見えます。しかし、モデル構造・入出力定義・学習条件のもとで特定の振る舞いを実現している以上、重みと振る舞いの間には反証可能な計算規則や構造的対応が存在する可能性があります。

本研究の目的は、次の3点を小規模な実験系で検証することです。

1. **抽出の検証**：学習済みモデルの構造と重みから、振る舞い・適用条件・失敗条件を記述した人間可読な中間表現（Model Semantic IR）を抽出できるか。
2. **双方向性の検証**：Model Semantic IR 上で行った意味単位の編集を重みへ書き戻したとき、編集前に IR が予測した入力集合では意図どおりに振る舞いが変わり、変化しないと予測した入力集合では振る舞いが保たれるか。
3. **非一意性と限界の切り分け**：同一の入出力機能を持つ異なる重み表現（隠れユニットの置換や正スケーリングなど）に対して同等の意味を抽出できるか、また学習によって共有・絡み合った構造（多義性・重ね合わせ）がどこで局所編集を阻むかを観測できるか。

### 2.2 Cerune 本体の可観測性・証明との責務の区別

Cerune 本体には、[可観測性の契約](https://github.com/Cerune-Lang/Cerune/blob/master/docs/design/observability.ja.md) および [Lean での意味の対応とプログラムの証明](https://github.com/Cerune-Lang/Cerune/blob/master/docs/design/lean-verification.ja.md) があります。これらと本研究は、扱う対象と方向が明確に異なります。

| 観点 | Cerune 本体の可観測性・証明 | 本研究（Nerune Issue #1） |
| --- | --- | --- |
| 出発点 | 人間が書いたソースコード（既知のプログラム意味論） | 学習等で得られた重みとモデル構造（未知の内部規則） |
| 主な方向 | ソース → IR → 実行結果の変換における意味保存の確認 | 重み → Model Semantic IR の抽出と、編集後の IR → 重みの往復検証 |
| 観測と変更の関係 | 観測用 API は読み取り専用であり、観測情報から IR を書き換えない | 抽出された IR の妥当性を検証する手段として、IR 編集と重み書き戻しを行う |
| 成否の扱い | 既知の契約に対する一致・証明または明示的な拒否 | 編集前の反証可能な予測と、書き戻し後の実測の一致・不一致および副作用の計測 |

---

## 3. 関連研究の調査と本研究の位置づけ

本研究は単独の孤立した問いではなく、複数の研究領域の交差点に位置します。主要な関連領域と本研究との接点を次の表に整理します。

| 研究領域 | 代表的な研究・手法 | 主な関心・成果 | 本研究（Model Semantic IR）との接点と違い |
| --- | --- | --- | --- |
| Weight-Space Programming | Takehi et al., *Sparks of Weight-Space Programming* (2026-11) | LLM が生の重み行列からタスクを推測し、勾配法なしで重みを直接構築・局所修正する初期現象を報告。 | 本研究の直接の着想源。LLM によるアドホックな重み操作に留めず、人間が検証・編集できる明示的な中間表現と反証プロトコルを問う点が異なる。 |
| Self-Rewriting | Fan et al., *Language Models Can Rewrite Their Own Weights* (2026-11, arXiv:2611.21885) | 言語モデルが自身の失敗観測から重み編集案を生成し、同一の未見プロンプト・シードで元の重みと編集後の重みを比較して振る舞い予測を直接検証。 | 著者の一人である `@markerthu` 氏より Issue #1 へコメントあり。編集後の行動検証という考え方を継承しつつ、Model Semantic IR によって「編集前の予測」を明示的な中間表現へ外在化する点が接続する。 |
| Mechanistic Interpretability（機構的解釈可能性） | Causal Abstraction / Interchange Intervention (Geiger et al.)、Causal Scrubbing (Redwood Research)、Sparse Autoencoders (SAEs) と Circuit Tracing / Attribution Graphs (Anthropic) | 多義的なニューロンを単義的特徴へ分解し、回路（計算グラフ）を同定して、活性化差し替え介入により因果的忠実性を検証。 | 「単なる説明ではなく因果介入で反証する」という科学的方法論を強く共有する。既存研究の中心が推論時の活性化介入であるのに対し、本研究は重みパラメータへの書き戻し（双方向性）を検証軸に置く。 |
| Neural-to-Program / コンパイル済みモデル | RASP (Weiss et al., 2021)、Tracr (Lindner et al., 2023) | 記号 DSL（RASP）を中間表現（Craft）経由で Transformer の重みへコンパイルし、解釈可能性手法の正解（Ground Truth）付き実験台を構築。 | 「既知の規則を手組み・コンパイルしたモデル」と「勾配学習したモデル」を比較する対照実験設計の指針となる。本研究はコンパイルだけでなく、デコンパイル→編集→書き戻しの往復を扱う。 |
| Model Editing（モデル編集） | ROME (Meng et al., 2022)、MEMIT (Meng et al., 2023)、RippleEdits (Cohen et al., 2023)、連続編集の崩壊分析 (Gupta et al., 2024) | 知識の格納箇所を特定して重みを局所更新し、有効性（Efficacy）・汎化性（Generalization）・局所性（Specificity / Locality）・波及効果（Ripple Effects）で評価。 | 編集評価の3軸と波及効果の概念をそのまま評価設計へ取り入れる。対象を事実トリプル（Subject-Relation-Object）の記憶更新ではなく、計算規則（条件・領域・寄与）の表現と編集へ広げる点が異なる。 |
| Weight-Space Symmetry（重み空間の対称性） | Deep Weight Spaces (Navon et al., 2023)、Permutation Equivariant Neural Functionals (Zhou et al., 2023) | 隠れユニットの置換対称性（$S_N$）や ReLU の正スケーリング対称性（$\mathbb{R}_+^*$）の下で入出力関数が不変になる構造を解析し、同変アーキテクチャを構築。 | Issue #1 の「非一意性」の問いに直結する。同一機能を持つ置換・スケーリング変換モデルに対して抽出結果が正規化一致することを、見かけの数値パターンと機能的規則を区別する対照試験として組み込む。 |
| 区分線形解析（ReLU MLP の幾何） | 連続区分線形（CPWL）関数としての ReLU MLP 解析、線形領域（凸多面体）の厳密抽出（OpenBox 等） | ReLU MLP が入力空間を凸多面体に分割し、各領域で局所アフィン写像 $y = A_r x + b_r$ を計算する性質を厳密に解析。 | 最小実験（小規模 ReLU MLP）において、曖昧な言語説明に頼らず、活性化パターン・超平面境界・局所線形規則を厳密に抽出・記述するための数学的足場となる。 |

### 本研究が狙う独自の焦点

上記を踏まえると、本研究の独自性は次の組み合わせにあります。

- **説明文ではなく予測可能な IR を作る**：Model Semantic IR はコメントではなく、任意の入力に対して振る舞いや編集後の変化を予測できる構造化表現とする。
- **機構的解釈可能性とモデル編集を往復で接続する**：抽出（重み → IR）の正しさを、編集と書き戻し（IR 編集 → 重み）の予測一致率で検証する。
- **事前固定の2集合による反証を中核に置く**：Issue #1 のコメントで提案された「変化すべき入力集合」と「不変であるべき入力集合」を編集前に固定し、後付けの解釈を防ぐ。
- **失敗と分離不能性を一次成果として扱う**：「すべて綺麗に編集できる」ことを前提にせず、学習済みモデルで共有超平面や多義性によって局所編集が漏洩（波及）する条件自体を定量記録する。

---

## 4. 研究上の問い（RQ）と反証条件

Issue #1 の5つの問いを、Phase 1（小規模 MLP の最小実験）で直接扱う問いと、Phase 2 以降へ切り分ける問いに整理します。

### Phase 1 で直接検証する問い

| ID | 研究上の問い | 反証・判定の観点 |
| --- | --- | --- |
| RQ1 | **意味的対応の抽出**：小規模 MLP の構造と重みから、入力条件・活性化領域・出力への寄与を構造化規則としてどこまで正確に抽出できるか。 | 抽出した IR から計算される予測出力と、元モデルの実行出力が独立ホールドアウト集合上で一致するか。既知の手組みモデルと学習済みモデルで抽出精度・簡潔さにどの差が出るか。 |
| RQ2 | **双方向編集の成立性**：IR 上の限定的な意味編集を重みへ書き戻したとき、編集前に IR が予測した「変化集合」と「不変集合」の双方で予測どおりの結果が得られるか。 | 変化集合での有効性（Efficacy）だけでなく、不変集合での維持率（Locality / Specificity）を同時に満たすか。片方しか満たさない場合は、分離不能または変換不備として記録する。 |
| RQ3 | **対称性・非一意性への頑健性**：隠れユニットの置換や正スケーリングを施した機能等価モデルから、正規化の下で同等の IR を抽出でき、同じ IR 編集を同様に適用できるか。 | 重みの並び順やスケールに依存して抽出結果や編集成否が変わる場合、その抽出法は見かけの数値パターンに依存していると判定する。 |
| RQ4 | **手組みモデルと学習済みモデルの差**：同じ入出力仕様を満たす手組みモデルと勾配学習モデルで、抽出される意味単位の分離度と編集時の波及（リーク）はどう異なるか。 | 学習済みモデル特有の冗長ユニット、死んだユニット、共有境界による波及パターンを分類・定量化できるか。 |

### Phase 2 以降で扱う問い（Phase 1 の対象外）

- **アーキテクチャ横断の一般性**：深層 MLP、CNN、Attention / Transformer への拡張可能性。
- **コスト比較（RQ5）**：IR 経由の直接編集と、再学習・ファインチューニングとの計算資源・品質・検証コストの比較。
- **Cerune / Quantelia / Nerune への統合設計**：どの抽象化が言語または数値・ML ライブラリ側で有用かの判断。

---

## 5. Model Semantic IR の最小設計案（v0 ドラフト）

Model Semantic IR v0 は、「人間が読んで納得できる説明」ではなく、次の3つの役割を満たす構造化表現として設計します。

1. **実行可能な意味記述**：入力に対する条件判定と出力計算を、モデルの生重みとは独立に評価できる。
2. **重みとの対応（出自）の保持**：各意味要素がモデルのどの層・どのユニット・どのパラメータ部分集合に対応し、どの要素間で共有されているかを追跡できる。
3. **三値の認識状態の明示**：Issue #1 の注意点に従い、「確認された規則（存在する）」「対象領域に該当しない（存在しない）」「データ・解析範囲外で判定不能（未知）」を混同しない。

### 小規模 ReLU MLP 向け IR v0 の構成要素

最小実験の対象を ReLU 活性化を持つ小規模 MLP とする場合、IR v0 は以下の層構造（例：JSON または YAML でシリアライズ可能なデータ構造）で表現できます。

```text
ModelSemanticIR (v0)
├─ metadata
│   ├─ model_spec          : 層構造、入力次元、出力次元、活性化関数、定義域（入力範囲）
│   ├─ provenance          : モデル種別（handcrafted / trained / symmetry_transformed）、seed、学習設定
│   └─ canonicalization    : 対称性正規化の方式（例：超平面法線の単位化と辞書順ソート）
├─ primitives（基本意味要素）
│   └─ boundary_planes[]   : 各有効隠れユニットが定義する入力空間の半空間条件
│                            （正規化法線ベクトル n、しきい値 c、対応ユニット ID、活性状態ステータス）
├─ regions_or_rules[]（意味単位：領域と局所規則）
│   ├─ rule_id             : 正規化済みルール識別子
│   ├─ condition           : 領域を規定する半空間条件の連言（凸多面体）と活性パターン
│   ├─ local_behavior      : 領域内の局所アフィン写像 y = A_r x + b_r および出力クラス・意味ラベル
│   ├─ support_status      : observed（入力定義域内に非空領域を確認） / empty（幾何学的に不能） / unknown（未検証）
│   └─ shared_dependencies : この領域の境界を他領域と共有している boundary_plane の一覧
└─ edit_interface（許容される編集操作と事前予測）
    ├─ op_type             : 例：shift_boundary / scale_local_output / flip_region_decision
    ├─ target_ref          : 対象とする boundary_plane または rule_id
    ├─ predicted_effect    : 編集によって出力が変わると予測される領域・条件
    ├─ predicted_invariant : 編集後も出力が不変であると予測される領域・条件
    └─ predicted_conflict  : 共有境界により波及リスクがあると事前に警告される領域・条件
```

### この設計が重要な理由

- **正規化により非一意性を検証できる**：隠れユニットの入力重み $w_i$ とバイアス $b_i$ を $\|w_i\|_2$ で正規化し（出力側重みに $\|w_i\|_2$ を吸収）、正規化済み超平面を標準順序で並べることで、置換対称性（$S_N$）および正スケーリング対称性（$\mathbb{R}_+^*$）に対する不変性を直接テストできます。
- **共有境界の明示が波及予測につながる**：`shared_dependencies` を IR に持たせることで、「あるルールを編集すると、同じ超平面を共有する別の領域にも波及する」という構造的制約を、編集実行前に IR 自身が予測・警告できます。

---

## 6. 最小検証実験の設計（Phase 1：Python プロトタイプ）

### 6.1 題材（小規模 MLP フィクスチャ）の選定

最初の題材は、次の条件をすべて満たす必要があります。

- 入力空間と正解規則を人間が完全に把握・可視化できる。
- 既知の規則を手組み（解析的に重み構成）した MLP を作れる。
- 勾配法（PyTorch 等）でも高い精度で安定して学習できる。
- 「一部の規則だけを書き換える」意味編集と、「他の領域は変えない」不変条件を明確に定義できる。

候補の比較は次の表のとおりです。

| 候補タスク | 入力・出力 | 利点 | 注意点 | 推奨度 |
| --- | --- | --- | --- | --- |
| **A. 2次元区分領域分類（軸平行＋斜め境界の複合ルール）** | 入力 $x \in [-1, 1]^2$、出力 2クラスまたは3クラス | 手組み ReLU MLP が容易に構成でき、2D 平面上で決定境界・凸多面体・変化集合・不変集合を直感的に可視化できる。しきい値移動や1領域のみのクラス反転など編集シナリオが豊富。 | 境界近傍の微小誤差の扱いを明示する必要がある（マージン領域の分離）。 | **第1候補（推奨）** |
| **B. 2次元区分線形回帰（区分ごとの傾き・オフセット規則）** | 入力 $x \in [-1, 1]^2$、出力 $y \in \mathbb{R}$ | 各領域の局所アフィン写像 $y = A_r x + b_r$ を連続値のまま厳密比較できる。連続出力のため、微小なリーク（副作用）の大きさを数値誤差として精密に測れる。 | 連続値全体の変更が他領域と連続性で繋がるため、ReLU の連続性制約による波及が必然的に起きる（逆にその制約を測る題材としては非常に優秀）。 | **第2候補（連続値検証用）** |
| **C. 小規模ブール論理・しきい値回路（例：3変数または4変数の論理規則）** | 入力 $\{0, 1\}^d$ または連続緩和、出力 $\{0, 1\}$ | 論理式と意味 IR の対応が明快。 | 離散入力点だけでは点の間にある重みの自由度が大きく、学習モデルが意図しない境界を引きやすい。 | 補助・将来候補 |

第1実験では、より多くの実現例と観測記録を残すため、**タスク A（2次元区分領域分類）** と **タスク B（2次元区分線形回帰）** の両方を並走して実施します。

### 6.2 比較する3系統のモデル（フィクスチャ群）

同じ入出力仕様とテスト集合に対し、次の3系統のモデルを用意して比較します。

1. **手組みモデル（Handcrafted Baseline）**：仕様の規則を解析的に重みへ構成した 1隠れ層または2隠れ層の ReLU MLP。意味単位と重みの対応が既知の基準系として機能する。
2. **学習済みモデル（Trained Models）**：複数の固定ランダムシードと複数の隠れ幅（例：最小に近い幅と、冗長性のある広めの幅）で勾配学習した ReLU MLP。自然発生する冗長ユニット、死んだユニット、複数領域で共有された境界を観測する。
3. **対称性変換モデル（Symmetry-Transformed Controls）**：上記1・2のモデルに対し、隠れユニットのランダム置換（$S_N$）および正スケーリング（$\alpha_i > 0$ で入力重み・バイアスを $\alpha_i$ 倍、出力重みを $1/\alpha_i$ 倍）を適用したモデル。入出力関数が機械精度の範囲で同一であることを確認したうえで、IR 抽出と編集の再現性を検証する対照実験に使う。

### 6.3 双方向検証プロトコル（事前固定2集合による反証テスト）

Issue #1 における `@markerthu` 氏の提案を取り入れ、すべての編集実験は次の厳格な順序で実行します。テスト集合の生成と固定を、**IR 編集を重みへ適用する前**に完了させる点が核心です。

```mermaid
flowchart TD
    M0["1. 対象モデル M0 を固定<br/>(構造・重み・定義域)"] --> EXT["2. 重み → IR 抽出<br/>(Model Semantic IR v0)"]
    EXT --> FID["3. 抽出忠実度の検査<br/>(独立評価集合で M0 と IR を比較)"]
    FID --> SPEC["4. IR 編集操作 ΔIR を定義"]
    SPEC --> FREEZE["5. 編集前にホールドアウト集合を固定<br/>・E: 変化予測集合 (Effect set)<br/>・I: 不変予測集合 (Invariance set)<br/>・B: 境界/未知集合 (Boundary/Unknown)"]
    FREEZE --> APPLY["6. IR 編集を重みへ書き戻し<br/>(M0 + ΔIR → M1)"]
    APPLY --> EVAL["7. M1 を固定済みの E, I, B で実測<br/>(Efficacy / Locality / 波及・失敗を記録)"]
```

ホールドアウト入力集合の役割分担は次の表のとおりです。

| 集合 | 定義（編集前に IR の規則から決定・固定） | 編集後モデル $M_1$ に対する期待と検証の意味 |
| --- | --- | --- |
| **Effect set ($E$)** | 元の IR と編集後の IR で予測結果が異なる入力点（境界から一定マージン $\epsilon$ 以上離れた点）。 | $M_1$ の出力が、編集後 IR の予測する新しい振る舞いへ変化していること（有効性・汎化性の検証）。 |
| **Invariance set ($I$)** | 元の IR と編集後の IR で予測結果が同一である入力点（編集境界および共有境界からマージン $\epsilon$ 以上離れた点）。 | $M_1$ の出力が $M_0$ の出力から変化していないこと（局所性・副作用なしの検証）。 |
| **Boundary / Ambiguous set ($B$)** | 移動前後の境界からマージン $\epsilon$ 以内の近傍点、または IR が `unknown` / `predicted_conflict` と判定した領域の入力点。 | 成功・失敗の混入を防ぐため $E, I$ から分離し、境界移行や共有境界による波及の実態を別途観測・記録する。 |

### 6.4 評価指標の定義

実験ごとに、次の指標を自動計算して記録します。

| 指標名 | 対象 | 定義 | 意味 |
| --- | --- | --- | --- |
| **Extraction Fidelity** | $M_0$ と抽出 IR | 独立テスト集合上で、抽出 IR の予測出力と $M_0$ の実出力が一致する割合（回帰では最大誤差・MAE）。 | 抽出された IR が元モデルの振る舞いを忠実に捉えているか。 |
| **Symmetry Canonical Match** | 元モデルと対称性変換モデル | 置換・正スケーリング後のモデルから抽出した IR が、正規化後に元の IR と同型・一致する度合い。 | 抽出法が見かけの重み配列ではなく機能的構造を捉えているか。 |
| **Edit Efficacy ($E$)** | $M_1$（集合 $E$ 上） | 集合 $E$ において、$M_1$ の出力が編集後 IR の予測値と一致する割合。 | IR 編集が意図した対象領域へ正しく書き戻されたか。 |
| **Edit Locality / Specificity ($I$)** | $M_1$（集合 $I$ 上） | 集合 $I$ において、$M_1$ の出力が編集前モデル $M_0$ の出力と一致し続ける割合。 | 対象外の領域を壊さずに編集できたか。 |
| **Prediction Calibration（予測整合性）** | IR の警告と実測波及 | IR が事前に `predicted_conflict`（波及リスクあり）と警告した領域と、実際に $M_1$ で出力変化が起きた領域の一致度。 | 「どこが独立に編集でき、どこが波及するか」を IR が事前に見抜けるか。 |

### 6.5 失敗例・不確実性の記録契約

本研究では「うまく編集できた例」だけを集めることを禁止します。各実験ランの成果物には、成功指標に加えて次の項目を必ず保存します。

- 再現情報：Python・ライブラリの版、乱数シード、モデル構造、学習ハイパーパラメータ、編集前の重みスナップショット、固定済みの $E, I, B$ 集合。
- 失敗分類：次のいずれに該当するかを区別して記録する。
  1. **抽出失敗**：IR が $M_0$ の振る舞いを再現できていない。
  2. **対称性破綻**：置換・正スケーリングで異なる IR または異なる編集結果になる。
  3. **書き戻し無効（Efficacy 不足）**：$E$ 上で期待した変化が起きない。
  4. **副作用・波及（Locality 破綻）**：$I$ 上で意図しない出力変化が起きる。
  5. **構造的分離不能**：学習モデルで複数領域が同一ユニット・同一超平面を共有しており、単一重みパッチでは $E$ と $I$ を両立できない（モデル編集の限界として重要な知見）。

---

## 7. 段階的ロードマップとスコープの境界

| 段階 | 目標 | 完了条件 | 扱わない範囲 |
| --- | --- | --- | --- |
| **Phase 0：研究設計（現在）** | 目的、関連研究の位置づけ、IR v0 案、反証プロトコルの合意。 | 本書の未決事項（第8節）が確定し、第1実験の仕様が固定されること。 | 大規模モデルや Cerune 本体実装。 |
| **Phase 1：最小プロトタイプ（Python）** | 2D 小規模 ReLU MLP（手組み・学習・対称性変換の3系統）で抽出→予測固定→書き戻し→評価を一貫実行。 | 3系統すべてで指標と可視化・失敗分類が自動出力され、再現可能な実験記録が残ること。 | Transformer、深層ネットワーク、一般の任意アーキテクチャ。 |
| **Phase 2：書き戻し手法と構造的制約の比較** | 解析的パッチと制約付き局所最適化など複数の書き戻し手法を比較し、学習モデルの共有構造による限界を特定。 | どの条件で局所編集が成立し、どの条件で波及が避けられないかの整理表を作成すること。 | 再学習との大規模コスト比較（RQ5 の本格検証）。 |
| **Phase 3：拡張可否とエコシステム接続判断** | より複雑なモデル（多層・高次元・小規模 Attention 等）へ拡張可能か、また Nerune / Quantelia / Cerune へ持ち帰る抽象化があるかを判断。 | 継続・方針転換・中止の判断と、Nerune 側へ取り込む場合の設計要件書を作成すること。 | 根拠のない Cerune 言語仕様の先行的変更。 |

---

## 8. Phase 1 の確定事項と今後の検討課題

Phase 1 の着手にあたり、当初の未決事項は次のとおり確定しました。

| 項目 | 確定した方針 |
| --- | --- |
| 第1実験の題材 | **タスク A（2次元区分領域分類）** と **タスク B（2次元区分線形回帰）** を並行して実施し、離散クラス判定と連続値誤差の両面から観測記録を残す。 |
| 重み書き戻しの比較構成 | **Stage 1（解析的・直接パッチ）** をベースラインとし、学習済みモデルで波及や有効性不足が生じるケースに対し **Stage 2（IR 制約付き最小変更ソルバ）** を適用する2段階構成とする。評価の独立性を保つため、Stage 2 は固定済みのホールドアウト集合 $E, I, B$ を一切参照せず、IR 自身の規則のみから制約を生成する。 |
| 実験コード・記録の配置 | Cerune 本家の `experiments/` と同じ管理方式を採用し、`experiments/README.md` と `experiments/model_semantic_ir/` 配下にスクリプト、観測 JSON、自動テスト、結果記録（`README.md`）を保存する。 |

### Phase 1 の結果を受けて判断する次期論点

- Stage 1 と Stage 2 の比較から見えてきた「共有超平面・冗長ユニット」に対する IR の記述強化（例：ユニット群の束や部分空間単位での表現）。
- 1隠れ層から2隠れ層以上の多層 MLP へ拡張した際の、区分線形領域抽出と書き戻しの計算量・精度の変化。
- 実験で得られた有効な抽象化を、どの粒度で Nerune / Quantelia の API 設計へ反映するか。

---

## 9. 参考文献・参照資料

### 直接の参照元

- Hokutaka, [Nerune Issue #1: 学習済みモデルの重みと機能の意味論・編集可能な中間表現の探索](https://github.com/Cerune-Lang/Nerune/issues/1) およびコメント（`@markerthu` 氏との議論）
- Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab, *Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights* (2026-11), <https://rikiyat.github.io/blog/weight-space-programming/>
- Jiajun Fan et al., *Language Models Can Rewrite Their Own Weights* (2026-11), arXiv:2611.21885, <https://arxiv.org/abs/2611.21885>

### 関連研究（機構的解釈可能性・モデル編集・重み空間・区分線形解析）

- Atticus Geiger et al., *Causal Abstractions of Neural Networks* (NeurIPS 2021) / *Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations* (Distributed Alignment Search)
- Lawrence Chan et al. (Redwood Research), *Causal Scrubbing: A method for rigorously testing interpretability hypotheses* (2022)
- Gail Weiss, Yoav Goldberg, Eran Yahav, *Thinking Like Transformers* (RASP, ICML 2021)
- David Lindner, János Kramár, Matthew Rahtz, Thomas McGrath, Vladimir Mikulik, *Tracr: Compiled Transformers as a Laboratory for Interpretability* (NeurIPS 2023)
- Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov, *Locating and Editing Factual Associations in GPT* (ROME, NeurIPS 2022)
- Kevin Meng, Arnab Sen Sharma, Alex Andonian, Yonatan Belinkov, David Bau, *Mass-Editing Memory in a Transformer* (MEMIT, ICLR 2023)
- Roi Cohen et al., *Evaluating the Ripple Effects of Knowledge Editing in Language Models* (RippleEdits, TACL 2024 / 2023)
- Akshat Gupta, Anurag Rao, Gopala Anumanchipalli, *Model Editing at Scale leads to Gradual and Catastrophic Forgetting* (ACL 2024)
- Aviv Navon et al., *Equivariant Architectures for Learning in Deep Weight Spaces* (ICML 2023)
- Allan Zhou et al., *Permutation Equivariant Neural Functionals* (NeurIPS 2023)
- Anthropic Interpretability Team, *Towards Monosemanticity* (Sparse Autoencoders) / *Circuit Tracing: Revealing Computational Graphs in Language Models* (Attribution Graphs)
- Lingyang Chu, Xia Hu, Juhua Hu, Lanjun Wang, Jian Pei, *Exact and Consistent Interpretation for Piecewise Linear Neural Networks: A Closed Form Solution* (OpenBox, KDD 2018)

### Cerune 関連文書

- [Cerune: 可観測性の契約](https://github.com/Cerune-Lang/Cerune/blob/master/docs/design/observability.ja.md)
- [Cerune: Lean での意味の対応とプログラムの証明](https://github.com/Cerune-Lang/Cerune/blob/master/docs/design/lean-verification.ja.md)
- [Cerune: 本体と周辺プロジェクトの役割](https://github.com/Cerune-Lang/Cerune/blob/master/docs/design/ecosystem.ja.md)
