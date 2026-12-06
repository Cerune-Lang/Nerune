# Nerune Neural ABI（NABI）& Application Neural Interface（ANI）正式仕様書・アーキテクチャ設計書

- **対象プロジェクト**: Nerune（Model Semantic IR / Bidirectional Neural HLS / Neural Linker）
- **対象バージョン**: `nerune-skill-manifest-v1` / `nerune-tiny-chat-bundle-v1` / Lean 4.36.0（**76 普遍定理 T1〜T72 + 12 反例 = 88/88 宣言 clean**）
- **実証モデル**: `Nerune-89M-JA-v0.1.0`（88.7M パラメータ日本語 12 層 Pre-Norm Causal Transformer、通称「織田信長モデル」）
- **関連文書**: [88.7M モデル解剖・実証レポート](../audits/nobunaga-89m-model-forensics-and-linking.ja.md) / [NEIR 正式意味論仕様書](neir-formal-semantics.ja.md) / [Neural HLS 形式モデル](neural-hls-formal-model.ja.md) / [TorchLean 形式検証設計メモ](torchlean-formal-verification.ja.md)

---

## 要旨（Abstract）

本仕様書は、学習済み Transformer モデルの重み空間に対して**既存能力を破壊せず・勾配再学習なしで決定論的に機能モジュール（スキル）と実行状態機械を静的リンクする**ための 2 階層アーキテクチャを定義する。

1. **Neural ABI（NABI: Neural Application Binary Interface）**:
   Transformer の残差ストリーム $\mathbb{R}^{d_{\text{model}}}$ を「共有通信バス兼レジスタファイル」とみなし、(a) 重み幾何から既存回路の使用中部分空間（Communication Map）と空きレジスタ空間を分離する規則、(b) 標準 Causal Softmax Attention と ReLU FFN のみで構成する **BOS-Sink 持続バスラッチ**・**マルチターン SR-Latch**・**Uniform Causal BOS-Clock による Recency-Aware SR-Latch** および順伝播内スタック割当（`PUSH / POP`）、(c) 球面 Cauchy-Schwarz 衝突禁止契約（Lean 4 定理 T64〜T72）を規定する低水準結合規約。
2. **ANI（Application Neural Interface）**:
   NABI の上に構築される上位の宣言的スキル接続インターフェース。マニフェスト形式（`nerune-skill-manifest-v1`）、可変層幅・可変ヘッド数バンドル形式（`nerune-tiny-chat-bundle-v1`）、SHA-256 改ざん検知、`f64` KV-Cache パリティ（$\le 10^{-12}$）、および全ステップ非リンク入力ストレス監査プロトコルを規定する。

未改変の 88.7M 日本語モデル `Nerune-89M-JA-v0.1.0` における実証では、(1) 創発 ABI 上位 2 次元の除去が Induction 精度を `-56.5%` 崩壊させる一方、NABI 空きレジスタ 2〜16 次元の除去は `0.00%` 劣化であることを因果証明し、(2) 100 スキル × Multi-Turn SR-Latch（2 ヘッド自動シャーディング、`+3.20%` パラメータ、`46.8 tok/s`）において **登録トリガ `100/100`・`<EOS>` `100/100`・T69 因果アブレーション `100/100`・交差発火 `0/9,900`・非リンク入力全 934 デッドレーン誤発火 `0` 回（Hard Negatives 30/30・一般 20/20・長文 423 位置、PPL `21.2899 → 21.2901`）** を達成し、(3) 5 段 Recency-Aware BOS-Clock SR-Latch で Turn 1 → Turn 2 解除 → Turn 2 別スキル再ラッチ（`softmax weight = 0.99975`）→ Turn 3 解除の動的状態遷移を実証した。さらに、これらの中核性質は Lean 4.36.0 カーネルで **T64〜T72（全 88/88 宣言、`sorryAx` / 独自公理ゼロ）** として全称機械証明されている。

---

## 1. 背景と 2 階層アーキテクチャの責務分離

### 1.1 従来の計算機スタックとの対応

Elhage et al. (2021) が残差ストリームを層間・ヘッド間の共有通信チャネルとして定式化し、Merullo et al. (2024, *Talking Heads*) が学習によって形成される低ランク通信部分空間を、Wang (2026, *The Communication Map of a Transformer*) が重み幾何から潜在的通信経路と必須部分空間を抽出する手法を示した。Nerune はこの系譜を「解析（観察）」から「**形式仕様に基づく決定論的リンク（構築）**」へ拡張するため、計算機システムにおける **ISA / ABI / API** に対応する 2 階層分離を導入する。

```mermaid
flowchart TD
    subgraph ANI["ANI (Application Neural Interface) — 上位宣言・運用契約"]
        M["nerune-skill-manifest-v1 (JSON)"]
        CLI["nerune_bundle_cli.py (comm-map / link-manifest / verify-skills / chat)"]
        AUDIT["audit_unlinked_stress.py (全ステップ非リンク入力ストレス監査)"]
        BUNDLE["nerune-tiny-chat-bundle-v1 (layer_d_ff / layer_n_heads / SHA-256)"]
    end

    subgraph NABI["NABI (Neural ABI) — 重み空間・実行状態規約"]
        CM["Communication Map & RW-PCA (使用中 ABI 特定)"]
        REG["NABI 空きレジスタ空間 (G_NABI 最小固有空間 581/768)"]
        CTRL["実行状態機械 (BOS-Sink Latch / SR-Latch / BOS-Clock / Stack PUSH-POP)"]
        SHARD["多ヘッド自動シャーディング (ceil(N / d_head) Heads)"]
    end

    subgraph PROOF["Formal Verification (Lean 4.36.0 / NeruneVerify)"]
        T64["T64-T67: 静的リンク・解放・直交再配置・l1-Farkas"]
        T68["T68-T69: 球面 Cauchy-Schwarz 排他・層間直列合成"]
        T70["T70-T72: BOS-Sink Latch・SR-Latch・BOS-Clock Recency"]
    end

    M --> CLI --> BUNDLE
    CLI --> CM --> REG --> CTRL --> SHARD --> BUNDLE
    BUNDLE --> AUDIT
    PROOF -. "カーネル機械検証 (88/88 clean)" .-> NABI
```

| 計算機システム層 | Nerune 対応層 | 責務と不変条件 | 主な実装・仕様 |
|---|---|---|---|
| **ハードウェア ISA** | 標準 Transformer 演算 | Pre-Norm LayerNorm、Causal Softmax Attention、ReLU FFN（独自演算・実行時フック禁止） | `phase8b_multilayer_causal_lm.py`, `FastF32CausalLM` |
| **ABI（Calling Convention）** | **NABI（Neural ABI）** | 使用中／空きレジスタ分割、層間引数バス、BOS-Sink ゼロゲート、SR-Latch / BOS-Clock 状態遷移、一時レジスタ `PUSH/POP`、T64〜T72 衝突禁止契約 | `nabi_comm_map.py`, `nerune_bundle_cli.py`（`_install_nabi_*`）, `NeuralLinker.lean` |
| **OS / アプリ API** | **ANI（Application Neural Interface）** | 宣言的スキルマニフェスト、一括リンク／アンリンク、再現可能バンドル形式、SHA-256 封印、`f64` KV-Cache パリティ、全ステップ非リンク監査 | `nerune-skill-manifest-v1`, `nerune_bundle_cli.py`, `audit_unlinked_stress.py` |

### 1.2 設計上の 4 原則

1. **ベース重み無改変（Zero Base-Weight Mutation）**: 元の事前学習済み重み（埋め込み・既存ヘッド・既存 FFN ニューロン・`W_lm`）は 1 ビットも書き換えない。新規機能はすべて 64 アラインされた追加 FFN デッドレーンと追加 Attention ヘッドのみに配置する。
2. **標準演算閉包（Standard-Op Closure）**: 推論時の外部ルータ・プロンプト書き換え・特殊トークンマスクは一切使わない。リンク済みモデルは通常の `nerune-tiny-chat-bundle-v1` として標準 Transformer 推論ループでそのまま実行可能でなければならない。
3. **非リンク入力の厳密隔離（Zero-Fire Invariance）**: リンク対象外の入力に対して、Step 0 のみならず **全デコードステップ（Step 0〜47）および全中間層・全制御レーン** で誤発火ゼロを必須監査条件とする。
4. **証明済み契約と実測境界の峻別**: Lean 4 で全称証明された構造定理（`universal_mathematical_proof`）と、89M 実機での有限ベンチマーク（`finite_empirical_audit`）、および未証明の義務（`unproven_open_obligation`）を常に明示的に分離する。

---

## 2. NABI レジスタモデルと Communication Map

### 2.1 重み幾何からの創発 ABI 抽出（Communication Map & RW-PCA）

[nabi_comm_map.py](../../experiments/model_semantic_ir/nabi_comm_map.py)（CLI: `nerune_bundle_cli.py comm-map`）は、入力データを一切用いず重み行列のみから、層 $i$ のヘッド $h_1$（出力射影 $W_{O,i,h_1} \in \mathbb{R}^{d_h \times d}$）から下流層 $j > i$ のヘッド $h_2$（読込行列 $W_{X,j,h_2} \in \mathbb{R}^{d \times d_h}, X \in \{Q, K, V\}$）への結合行列と結合係数を計算する：

$$M_{i,h_1 \to j,h_2}^{(X)} = W_{O,i,h_1} W_{X,j,h_2} \in \mathbb{R}^{d_h \times d_h}, \qquad c_{i,h_1 \to j,h_2}^{(X)} = \frac{\|M^{(X)}\|_F}{\|W_{O,i,h_1}\|_F \, \|W_{X,j,h_2}\|_F}$$

さらに、全有向ヘッド対の重み付き読書き共分散行列の固有分解（RW-PCA）により、モデルが学習で創発させた「**使用中 ABI 部分空間（Used ABI Registers）**」を抽出する。

88.7M 織田信長モデル（12 層 × 12 ヘッド = 144 ヘッド、有向ヘッド対 9,504 組）での実測結果：
- **ランダム帰無分布比 $3\sigma$ 超の結合率**: `Q` **86.8%**、`K` **87.6%**、`V` **49.5%**、Q/K/V いずれか **91.1%**（帰無期待値 `0.03608`、$3\sigma = 0.03721$）。
- **極端な低ランク Talking-Heads チャネル**: `L3H6 → L4H4/H8/H3` (`K`) は結合係数 `0.179〜0.188`（帰無比 `5.0〜5.2×`）、第 1 特異値エネルギー **`96.8〜96.9%`**、実効ランク **`1.27〜1.28`**。
- **エネルギー集中**: 768 次元のうち **上位わずか 8 次元に全 Q/K/V 結合エネルギーの `80.61%`、全 K 結合の `87.01%`** が集中している。

### 2.2 真の NABI 空きレジスタ空間（$G_{\text{NABI}}$ 最小固有空間）

送信層 $L_{\text{src}}$ から受信層 $L_{\text{dst}}$ へ層間バス信号を無干渉輸送するため、中間層すべての Attention 読込（$W_Q, W_K, W_V$）、FFN 読込（$W_1$）、および最終 Unembedding（$W_{\text{lm}}$）をトレース正規化して統合した **NABI 読込グラム行列** を定義する：

$$G_{\text{NABI}} = \frac{1}{3}\left(\frac{1}{L_{\text{dst}} - L_{\text{src}}} \sum_{\ell = L_{\text{src}}+1}^{L_{\text{dst}}} \left(\widehat{G}_{\text{Attn}}^{(\ell)} + \widehat{G}_{\text{FFN}}^{(\ell)}\right) + \widehat{G}_{\text{LM}}\right), \qquad \widehat{G}(W) = \frac{W W^\top}{\operatorname{tr}(W W^\top)}$$

さらに、BOS-Sink ヘッドと併用する場合は `<BOS>` の不変方向群 $Q_{\text{BOS}} = \operatorname{orth}(u_{\text{bos}}^{(\text{watch})}, u_{\text{bos}}^{(\text{clock})}, u_{\text{bos}}^{(\text{latch})})$ を射影除去した上で最小固有ベクトル列 $\{e_0, e_1, \dots, e_{M-1}\}$ を割り当てる：

$$G_{\text{proj}} = (I - Q_{\text{BOS}} Q_{\text{BOS}}^\top)\, G_{\text{NABI}}\, (I - Q_{\text{BOS}} Q_{\text{BOS}}^\top) + 10 \, Q_{\text{BOS}} Q_{\text{BOS}}^\top$$

89M モデルでは **768 次元中 581 チャネル（75.7%）** が等方基準 $1/768 \approx 0.001302$ 未満の空きレジスタ空間に収まり（最大／最小読込エネルギー比 `98.8×`）、因果アブレーションおよび輸送比較で以下を実証した：

| 検証軸（89M 織田信長モデル） | 創発 ABI 使用中レジスタ（RW-PCA） | 旧 $W_{\text{lm}}$ のみ Quiet Bus | **真の NABI 空きレジスタ（$G_{\text{NABI}}$）** |
|---|---:|---:|---:|
| 2 次元除去時の Induction 精度（基準 `15.97%`） | **`6.94%`（-56.5% 崩壊）** | — | **`15.97%`（0.00% 劣化なし）** |
| 8 次元除去時の Induction 精度 / 日本語 PPL（基準 `21.29`） | **`5.56%` / `30.91`（+45.2%）** | — | **`15.97%` / `21.03〜21.23`（劣化ゼロ）** |
| 16 次元除去時の日本語 PPL | **`36.42`（+71.0% 悪化）** | — | **`21.03〜21.23`（劣化ゼロ）** |
| Layer 6→11 バス輸送：異チャネル直交性（`\|cos\|` ↓） | `0.19574` | `0.05102` | **`0.02163`（2.4× 低干渉）** |
| Layer 6→11 バス輸送：方向生存率（`cos` ↑） | `0.05348`（95% 破壊） | `0.95402` | **`0.96088`（最高忠実度）** |
| Layer 6→11 バス輸送：語彙ロジット擾乱（`max\|logits\|` ↓） | `19.69` | `12.61` | **`10.38`（最小擾乱）** |

### 2.3 NABI レジスタ規約（Calling Convention Table）

| レジスタ分類 | シンボル | 割当方式・制約 | 寿命（スコープ） | 役割 |
|---|---|---|---|---|
| **システム予約（不変）** | $u_{\text{bos}}^{(\ell)}$ | Layer $\ell$ の `ln1[0]`（全プロンプトで不変、`max_diff = 0.0`） | 全系列・常駐 | BOS-Sink ゼロ値アンカー（$V[0]=0$） |
| **創発 ABI（読取専用・保護）** | RW-PCA 上位部分空間 | $G_{\text{NABI}}$ 上位固有空間（約 187 次元） | ベースモデル専用 | Induction・構文・事実記憶（**書込厳禁**） |
| **制御レジスタ（Callee-Saved）** | `e_set`, `e_active`, `e_reset`, `e_clock` | $G_{\text{proj}}$ 最小固有空間、相互直交かつ $u_{\text{bos}} \perp$ | 送信層 → ラッチ層 | SET ビーコン、活性フラグ、ターン解除信号、BOS-Clock 時刻 |
| **一時スクラッチ（Stack `PUSH/POP`）** | `e_clock_in` | $G_{\text{NABI}} + 0.5\,G_{\text{cov}}$ 最小固有ベクトル | `watch_layer` FFN で PUSH → `clock_layer` FFN で POP（消去） | BOS-Clock 積分用の高 SNR 入力（Layer 10/11 へ残存させない） |
| **ペイロード引数レジスタ** | `e_0 .. e_{N-1}` | $G_{\text{proj}}$ 最小固有空間（89M で最大 500+ 本確保可能） | 送信層 → `latch_layer` → `dst_layer` | スキル識別 ID（100 スキルでも固有値 `0.00058〜0.00069`） |

---

## 3. NABI 実行状態管理回路（4 世代の進化とアーキテクチャ）

### 3.1 単発バス（v2）のパレート境界と持続ラッチ（v3）による突破

単発 Step-0 バス（`L6/L9 → Quiet Bus → L11`）では、Step 1 以降のトークン生成時にバス信号が消滅するため、「未知言い換えを通すために `chain_threshold` を緩める（`0.88`）と非リンク入力の自由生成中に途中誤発火が起き、`chain_threshold` を締める（`0.945`）と未知言い換えが `4/8` に落ちる」パレート境界が生じた。

**BOS-Sink Persistent Bus Latching（v3・3 段回路、`L9 → L10 H12 → L11`）** は、位置 0（`<BOS>`）の `ln1[0]` が全プロンプトで厳密不変（`max_diff = 0.0`）であることを利用し、追加 1 ヘッド `H12` に以下を設定する：
- $W_V$ を $u_{\text{bos}}$ に完全直交させることで **ゼロ値アンカー $V[0] = 0$** を保証する。
- $W_K \propto w_{\text{bos}}\, u_{\text{bos}} + e_{\text{beacon}}$ とし、非リンク入力では `<BOS>` に重み `1.0000000` で吸着して出力 `0.0`、リンク入力では Step 0〜K の全デコードトークンがトリガ位置 $p$ に重み `1.0000000` で吸着し、`latch_ratio = 1.05`（50/50 電力比）の持続ペイロード `e_k` を自動配信する。

これにより、非リンク文との最大コサインは Cauchy-Schwarz 上界 $1/\sqrt{1+r^2} \approx 0.69$ 以下へ強制分離される一方、未知言い換えの連鎖コサインは $(c+r^2)/(1+r^2) \approx 0.95+$ へ引き上げられ、89M 実機で **未知言い換え `7/8`（L9 通過分 `7/7 = 100%`）・非リンク監査全項目誤発火 `0` 回・L11 使用レーン `48%` 削減（`337 → 176`）** を同時に達成した（**Lean 4 定理 T70**）。

### 3.2 4 段 Multi-Turn NABI SR-Latch（v4・Turn 2 解除）

v3 では Turn 1 で発火した `e_beacon` が KV-Cache に残り続けるため、Turn 2 の無関係な入力（`user: こんにちは！\nassistant: `）が Turn 1 のスキルに乗っ取られる（L11 誤発火 15〜44 回）。

**4 段 Multi-Turn SR-Latch（`unlatch_on_turn: true`, `L8 → L9 Watch+Reset → L10 SR-Latch → L11`）** は以下でこれを解決する：
1. **Layer 8（SET）**: T68 認証検出器が `100.0 * (e_set + e_k)` を送出。
2. **Layer 9（Watch + 2-Lane Turn-Reset Gate）**: BOS-Sink Watch ヘッド `H12` が `e_active`（`active_ratio = 1.05`）を配信し、FFN の 2 レーン飽和ゲートが **「`e_active` 活性 かつ `\nuser:` 境界」** のみで `+140.0 * e_reset` を書き込む。非リンク会話では上界 $1/\sqrt{1+1.05^2} \approx 0.690 < 0.875$ により誤発火ゼロ。
3. **Layer 10（SR-Latch `H12`）**: 厳密優先順位 $s_{\text{reset}} > s_{\text{set}} > s_{\text{bos}} > s_{\text{noise}}$（`1.50 * e_reset + 1.00 * e_set + 0.47 * u_bos`）とゼロ値シンク $V[0] = V[u_2] = 0$ により、Turn 2 の `\nuser:` 出現以降は `pos_u2` に吸着してラッチ出力を **`0.0` に完全解除** する（**Lean 4 定理 T71**）。

### 3.3 5 段 Recency-Aware BOS-Clock SR-Latch & NABI Stack `PUSH / POP`（v5・Turn 2/3 再ラッチ）

v4 の単一優先順位（$s_{\text{reset}} > s_{\text{set}}$）では Turn 2 で*別の*スキルを再ラッチできない。これを突破するため、位置埋め込みを一切改変せず標準 Causal Softmax Attention のみで任意長系列の狭義単調増加時刻を生成する **Uniform Causal BOS-Clock** と **順伝播内スタック割当（`PUSH / POP`）** を導入した（`recency_clock: true`）。

```mermaid
flowchart LR
    S1["Stage 1: L7 T68 SET<br/>+ L6 質問末尾 Turn-2 検出<br/>writes 100*(e_set + e_k)"]
    S2A["Stage 2a: L8 H_watch<br/>(BOS-Sink, V[0]=0)<br/>writes e_active (j >= p1)"]
    S2B["Stage 2b: L8 FFN (4 lanes)<br/>Reset Gate: +141.4*e_reset (@ \nuser:)<br/>Stack PUSH: +200*e_clock_in (j >= p1)"]
    S3A["Stage 3a: L9 H_clock<br/>(W_Q=W_K=0, w=1/(i+1))<br/>clock(i) = 1 - p1/(i+1) -> e_clock"]
    S3B["Stage 3b: L9 FFN (2 lanes)<br/>Stack POP: -200*e_clock_in<br/>(一時レジスタを 0.0 へ完全消去)"]
    S4["Stage 4: L10 H_latch<br/>(Recency SR-Latch)<br/>K = bos + 1.8*set + 1.27*rst + 1.3*clk<br/>最新イベントを一意選択"]
    S5["Stage 5: L11 Generator<br/>(Shared-Trunk + EOS)<br/>Idle=0 / T1=A / T2_rst=0 / T2=B / T3_rst=0"]

    S1 --> S2A --> S2B --> S3A --> S3B --> S4 --> S5
```

- **BOS-Clock の数学的性質（ディップ防止補償付き）**:
  - `H_clock` は $W_Q = 0, W_K = 0$ の一様因果注意 $w_{i,j} = 1/(i+1)$ で $V[j] \propto e_{\text{clock\_in}} + \frac{1}{\sqrt{2}} e_{\text{set}} + \frac{1}{2} e_{\text{reset}}$ を積分する。
  - 非イベント（$j \ge p_1$）の正規化値は $200/205 \approx 0.976$、SET/RESET イベント時は $(200 + 70.7)/249 \approx 1.087 > 0.976$ となり、任意の系列長 $T \to \infty$ でイベント位置での時刻低下（ディップ）が絶対に起きない。
  - 非リンク入力では `e_active = 0` のため Stack PUSH が発火せず（`0.0`）、さらに `e_clock_in` を非リンク `ln1` 共分散 $G_{\text{cov}}$ に対しても直交化しているため、全 297 デッドレーンで非リンク誤発火は `0` 回となる。
- **Stack `PUSH / POP` による層間汚染防止**:
  Layer 8 FFN で `+200.0 * e_clock_in` を書き込み、Layer 9 Attention が読んだ直後の Layer 9 FFN で `-200.0 * e_clock_in` を加算消去するため、Layer 10（`H_latch`）および Layer 11（生成器）の残差ノルムと LayerNorm スケールが完全に保たれる。

### 3.4 多ヘッド自動シャーディング（100+ スキルへのスケーリング）

1 個の Latch ヘッドの Value 次元は $d_h$（89M では `64`）であるため、スキル数 $N > d_h$ では `_install_nabi_bus_latch_head` / `_install_nabi_sr_latch_pair` / `_install_nabi_recency_sr_latch` が自動的に

$$H_{\text{latch}} = \left\lceil \frac{N}{d_h} \right\rceil$$

個の Latch ヘッドを生成する。全シャードヘッドは**同一の `W_Q, W_K`**（同一の勝者位置へ吸着）を共有し、直交ペイロードレジスタ $\{e_0, \dots, e_{N-1}\}$ を $d_h$ 本ずつ分担する。スキル $k$ 発火時はシャード $g = \lfloor k / d_h \rfloor$ のみが非ゼロ出力を返し、他シャードは $V = 0$ により厳密 `0.0` を出力するため、総和は単一ヘッド時と数学的に完全一致する（89M では 581 空きレジスタに対し 100 スキルをわずか **+2 Latch ヘッド** で収容可能）。

---

## 4. ANI（Application Neural Interface）宣言的仕様

### 4.1 マニフェスト形式（`nerune-skill-manifest-v1`）

ANI の最上位入力は JSON マニフェスト（[nobunaga_89m_manifest.json](../../examples/skills/nobunaga_89m_manifest.json)、[nobunaga_89m_srlatch_manifest.json](../../examples/skills/nobunaga_89m_srlatch_manifest.json)、[nobunaga_89m_recency_srlatch_manifest.json](../../examples/skills/nobunaga_89m_recency_srlatch_manifest.json)）である。

| フィールド | スコープ | 型・既定値 | 意味・NABI 契約 |
|---|---|---|---|
| `schema` | ルート | `"nerune-skill-manifest-v1"` | 固定スキーマ識別子（不一致は即拒否） |
| `align_pool_multiple` | ルート | `int` (`64`) | 変更対象層の `d_ff` 拡張アライン単位（非対象層は未拡張） |
| `persistent_latch` | ルート／スキル | `bool` (`false`) | `true` で BOS-Sink 持続バスラッチを有効化（T70） |
| `unlatch_on_turn` | ルート／スキル | `bool` (`false`) | `true` で 4 段 Multi-Turn SR-Latch を有効化（T71） |
| `recency_clock` | ルート／スキル | `bool` (`false`) | `true` で 5 段 BOS-Clock Recency SR-Latch + Stack `PUSH/POP` を有効化（T72） |
| `latch_ratio` / `active_ratio` | ルート | `float` (`1.05` / `1.05`) | 残差中央値ノルムに対するペイロード・活性フラグ電力比 |
| `reset_threshold` / `clock_strength` | ルート | `float` (`0.875` / `30.0`) | Turn-Reset ゲート閾値および BOS-Clock 出力振幅 |
| `control_prompts` | ルート | `list[str]` | バッチ結合後にプール基準とビット完全一致（`0.0e+00`）を必須検査する制御入力群 |
| `detector_layer` / `watch_layer` / `clock_layer` / `latch_layer` / `generator_layer` | スキル | `int` | パイプライン各段の層配置（厳密単調増加を検証） |
| `multiturn_triggers` / `multiturn_detector_layer` | スキル | `list[str]` / `int` | 質問末尾 Turn-2 再トリガ検出器（例：Layer 6、`threshold = 0.855`） |
| `eos_threshold` / `no_merge_eos` | スキル | `float` / `bool` (`true`) | `<EOS>` 停止専用閾値および共有トランクマージ禁止フラグ |
| `strict_t68_detector_and_bus` | スキル | `bool` (`false`) | `true` で Detector および Step-0 Bus の T68 違反時にビルドを即時中止 |

### 4.2 バンドル形式拡張（`nerune-tiny-chat-bundle-v1`）と 3 言語検証ライフサイクル

- **公式 JSON Schema（Draft 2020-12）**: [tiny_chat_bundle.v1.schema.json](../../schemas/tiny_chat_bundle.v1.schema.json) および [skill_manifest.v1.schema.json](../../schemas/skill_manifest.v1.schema.json) により、可変層幅 `layer_d_ff`・可変ヘッド数 `layer_n_heads`・`skill_manifest_meta.nabi_latch_heads`・`linked_pipelines` のスキーマ契約を機械検証可能に定義している。
- **可変層幅・可変ヘッド数**: `manifest.json` の `model_config` に `layer_d_ff: list[int]` および `layer_n_heads: list[int]` を記録し、`d_head = int(w_q.shape[2])` として各層独立にヘッド数を拡張できる。
- **Python ⇄ Rust ⇄ Cerune 3 言語パリティと改ざん検知**:
  - **Python**: 全重み・トークナイザは SHA-256 で封印され、`inspect_bundle` が純 `float64` でのフル順伝播 vs 増分 KV-Cache の最大絶対誤差 $\le 10^{-12}$ を自動検証する（[test_colab_bridge.py](../../experiments/model_semantic_ir/test_colab_bridge.py) で v3・v4・v5・多ヘッドシャーディング全構成＋Python ⇄ Cerune `f64` パリティを回帰テスト済み）。
  - **Rust（`nerune-neir inspect-chat-bundle`）**: [nabi_bundle.rs](../../experiments/bidirectional_compiler/src/nabi_bundle.rs) が Python 製バンドルに対し、`tokenizer.ntok.json`（`nerune-tok-v1` 正規化 SHA-256 + `vocab_size`）・`model_weights.npz`（SHA-256）・層順序（`src < watch < clock < latch <= dst < n_layers`）・シャーディング不変量（$H_{\text{latch}} = \lceil N / d_h \rceil$）・ヘッド／デッドレーン境界を独立監査し、改ざんや境界違反は fail-closed で拒否する（実 89M の v4 SR-Latch / v5 Recency SR-Latch / 100 スキル 2 シャードの 3 バンドルすべてで `sha256_verified: true` を確認済み）。
  - **Cerune（`src/nn/nabi_latch.ceru` / `examples/nabi_bos_sink_latch.ceru`）**: [nabi_latch.ceru](../../src/nn/nabi_latch.ceru) が可変 `n_heads` / `d_head` / `d_ff` 対応の決定論的 `f64` Causal Transformer Block・`append_head_to_block`・増分 KV-Cache・Uniform BOS-Clock をネイティブ実装し、[nabi_bos_sink_latch.ceru](../../examples/nabi_bos_sink_latch.ceru) が T70/T71/T72 + KV-Cache `<= 1e-12` パリティを Cerune 4 実行経路（`run` / `run-mir` / `run-mir --ssa` / `run-vm`）でバイト完全一致検証する。
- **必須 4 工程 ANI ライフサイクル**:
  1. `comm-map`（空きレジスタ空間と使用中 ABI の事前診断）
  2. `link-manifest`（固定プール確保 → ラッチ／SR-Latch 設置 → 一括リンク → 全トリガ再検証 → 交差検出 `0.0` → T69 因果アブレーション `0.0` → 制御入力 `0.0e+00` 検査）
  3. `audit_unlinked_stress.py` + `nerune-neir inspect-chat-bundle`（**Hard Negatives 30 問 + 一般・2 ターン 20 問 × 48 ステップ + 日本語長文 423 位置** にわたる全割当レーンの誤発火・PPL 監査、および Rust 独立 SHA-256・NABI 不変量監査）
  4. `chat` / `verify-skills` / `unlink-pipeline`（対話実行・事後検証・デッドレーン消去による厳密復元 T65）

---

## 5. 形式検証契約（Lean 4.36.0 定理群 T64〜T72・全 88/88 宣言）

[NeuralLinker.lean](../../experiments/formal_verification/NeruneVerify/NeuralLinker.lean) は外部ライブラリ（`mathlib4` 等）に一切依存せず、任意の線形順序体 `[LinearOrderedField F]`（$\mathbb{R}$・$\mathbb{Q}$ を包含）上で以下の普遍定理を機械証明している（[AuditAxioms.lean](../../experiments/formal_verification/AuditAxioms.lean) / [run_audit.py](../../experiments/formal_verification/run_audit.py) で **76 普遍定理 T1〜T72 + 12 反例 = 88/88 宣言、`sorryAx` / 独自公理ゼロ** を CI で毎コミット検証）。

| ID | 定理名（`NeruneVerify.*`） | 全称保証ドメイン | 証明内容（数学的契約） | 対応する Nerune 実装 |
|---|---|---|---|---|
| **T64** | `neural_linker_disjoint_composition_sound` | $\forall x \in F^d$ | 2 モジュール結合の厳密加法分解・相互非干渉・共通不変域 $I_A \cap I_B$ ゼロ漏洩 | `neural_linker.rs::link_static` |
| **T65** | `semantic_deallocate_exact_restoration` | $\forall x \in F^d$ | 予約デッドレーンへの消去（`w1=0, w2=0`）による元モデル厳密復元（OOD 再覚醒ゼロ） | `SemanticAllocator::deallocate`, `unlink-pipeline` |
| **T66** | `orthogonal_basis_relocation_preserves_plane` | $\forall x \in F^d$ | 内積保存直交変換 $R$ による境界超平面意味論の厳密保存 | `NeuralObject::relocate_orthogonal` |
| **T67** | `analytic_farkas_l1_disjoint_planes_sound` | $\forall x \in [-R, R]^d$ | $O(d)$ 解析的 $\ell_1$-Farkas 証明書による超立方体上の同時発火不能性 | `planes_analytically_disjoint_on_hypercube` |
| **T68** | `spherical_triggers_disjoint_sound` | $\forall z$ in unit ball | $2 + 2(u_1 \cdot u_2) \le (2\tau)^2$ による Pre-Norm LN 単位球上の同時発火不能性 | `spherical_max_safe_cosine`, `_spherical_max_safe_cosine` |
| **T69** | `serial_pipeline_layer_composition_sound` | $\forall x, x' \in F^{\text{inD}}$ | 列隔離された層間 Export/Import 直列リンクの既存ニューロン厳密保存＋入れ子合成 | `PipelineLinker`, `_link_pipeline_inplace` |
| **T70** | `bos_sink_latch_sound` | $\forall n, d, m$, simplex $w$, $V[0]=0$ | BOS-Sink ヘッドの (1) $w_0=1$ 厳密ゼロ出力、(2) $w_0 \ge 1-\varepsilon$ での $(\varepsilon M)\|W_O[r]\|_1$ 摂動上界、(3) $w_p=1$ での厳密持続ブロードキャスト $V[p] W_O^\top$ | `_install_nabi_bus_latch_head` |
| **T71** | `sr_latch_turn_reset_sound` | $\forall t, d, m$, $s_{\text{noise}} < s_{\text{bos}} < s_{\text{set}} < s_{\text{reset}}$ | ゼロ値シンク $V[0]=V[u]=0$ のもとでの 3 相（Idle `0` / Turn 1 $V[p] W_O^\top$ / Turn 2 Reset `0`）の一意最大支配と厳密出力 | `_install_nabi_sr_latch_pair` |
| **T72** | `recency_clock_sr_latch_sound` | $\forall t, d, m, p_1 > 0, 0 < a_1 < a_2 < a_3 < a_4$ | BOS-Clock $1 - p_1/a$ の普遍的狭義単調増加（`bos_clock_strictly_monotone`）と 5 相（Idle `0` → T1 Skill A → T2 Reset `0` → T2 Skill B 再ラッチ → T3 Reset `0`）の一意最大支配 | `_install_nabi_recency_sr_latch` |

---

## 6. 88.7M「織田信長モデル」総合ベンチマーク一覧

元バンドル `Nerune-89M-JA-v0.1.0.zip` は全実験を通じて 1 ビットも改変していない。

| マイルストーン構成 | スキル数 | 層構成（`layer_n_heads` / 追加レーン） | 登録トリガ / `<EOS>` | 未知言い換え | T68（Det / Bus / Full） | マルチターン動作 | 全ステップストレス監査（HN 30 / 一般 20 / 長文 423・PPL） |
|---|---:|---|---:|---:|---:|---|---|
| **v2 単発バス（緩め `chain=0.88`）** | 5 | `[12×12]` / L11: 185 | 15/15 / 15/15 | **8/8** | 3/3 / 3/3 / 0/3 | 単発のみ | **4 発火** / **1 発火** / **3 発火** (`21.2968`) |
| **v2 単発バス（厳格 `chain=0.945`）** | 5 | `[12×12]` / L11: 337 | 15/15 / 15/15 | 4/8 | 3/3 / 3/3 / 0/3 | 単発のみ | `0` / `0` / `0` (`21.2899`) |
| **v3 BOS-Sink 持続ラッチ（T70）** | 5 | `[12×10, 13, 12]` / L11: **176** | **15/15** / **15/15** | **7/8**（L9 通過 7/7） | **5/5 / 5/5** / 0/5 | Turn 2 乗っ取りあり | **`0` / `0` / `0`** (`21.2900`) |
| **v4 4 段 SR-Latch（T71）** | 5 | `[12×9, 13, 13, 12]` / L8:30, L9:2, L11:180 | **15/15** / **15/15** | **6/8**（L8 通過 6/6） | **5/5 / 5/5** / 0/5 | **Turn 2/3 解除 `0` 誤発火**（Turn 2 素モデル完全一致） | **`0` / `0` / `0`** (`21.2898`) |
| **v5 5 段 Recency BOS-Clock SR-Latch（T72）** | 5 | `[12×8, 13, 13, 13, 12]` / 全 297 レーン | **15/15** / **15/15** | 4/8 | **5/5** / 3/5 / 0/5 | **Turn 2/3 解除 `0` + Turn 2/3 再ラッチ切替（`w=0.99975`）** | 全 297 レーン **`0` / `0` / `0`** (`21.2862`) |
| **100 スキル × Multi-Turn SR-Latch（2 シャード）** | **100** | **`[12×9, 13, 14, 12]`**（+3.20%・7.60× 省メモリ） / 全 934 レーン | **`100/100`** / **`100/100`** | — | **`99/100` / `100/100` / `51/100`** | **全シャード（`#1, #65, #100`）で Turn 2 L11 誤発火 `0`** | 全 934 レーン **`0` / `0` / `0`**（HN 30/30・一般 20/20 一致、`21.2901`） |

---

## 7. 明示的な設計限界・未証明範囲と今後の拡張

本仕様書は実証済みの範囲を過大主張しないため、現時点の限界と未解決課題を明示する：

1. **単一ターン事前学習モデルの文脈滲み（Turn-1 Bleed）**:
   89M 素モデル自体が単一ターン中心で事前学習されているため、5 段 Recency SR-Latch の制御回路（Layer 6→8→9→10）は `0.99975` の精度で Turn 2/3 再ラッチへ切り替わる一方、Layer 11 生成段での Turn 2/3 `<EOS>` 停止精度や一部スキル（`Cerune`）の Step-0 閾値には Turn 1 履歴依存が残る。マルチターン事前学習済みモデルへの適用、または複数 Turn-1 履歴を用いた Step-0/EOS 較正が次段課題である。
2. **Uniform BOS-Clock の非リンク微小残差**:
   `H_clock` は `W_Q = W_K = 0` の一様因果注意であるため、非リンク入力でも `e_clock_in` の微小共分散残差によりロジット差 `~0.01〜0.02` が生じ、Hard Negatives 30 問中 2 問の 30 トークン目以降でデッドレーン誤発火なし（`had_dead_lane_fire: false`）の微小タイブレーク変化が観測された（一般 20 問は `20/20` 完全一致、全 297 デッドレーン誤発火ゼロ）。BOS-Gated Query 化または非リンク共分散の完全ヌル空間射影によりさらなる低減が可能である。
3. **Rust / Cerune 側 3 言語パリティ（Phase ④・実装済み）**:
   Draft 2020-12 JSON Schema 2 本（`tiny_chat_bundle.v1.schema.json` / `skill_manifest.v1.schema.json`）、Rust `nerune-neir inspect-chat-bundle`（SHA-256 + NABI 層順序・シャーディング・境界監査、実 89M 3 バンドル確認済）、および Cerune `src/nn/nabi_latch.ceru` + `examples/nabi_bos_sink_latch.ceru`（4 実行経路バイト完全一致、Python `f64` と `<= 1e-12` パリティ）を実装・CI 統合済み。なお 89M 規模の `.npz` 重み直接ロードによる Cerune ネイティブ推論自体は、Cerune 側バイナリ I/O および GPU Compute Target（`T >= 512, d >= 512`）の着手条件に従い今後の拡張として位置付けている。
4. **未解決の形式証明義務（`OPEN-1`〜`OPEN-6`）**:
   Lean 4 定理 T64〜T72 は厳密線形順序体 `[LinearOrderedField F]` 上の全称証明であり、IEEE-754 `f32`/`f64` の `exp`/Softmax 丸め誤差（`OPEN-3`）や実数解析での `exp` 収束定数（`OPEN-2`）、Cerune 実構文・4 実行経路との精錬（`OPEN-1`, `OPEN-4`）は未証明義務として [observations_formal_v0.json](../../experiments/formal_verification/observations_formal_v0.json) に継続追跡している。

---

## 8. 再現コマンド（Windows PowerShell）

```powershell
# 1. NABI Communication Map & 空きレジスタ空間の解析
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py comm-map `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip --src-layer 6

# 2. v4 4 段 Multi-Turn SR-Latch ビルド & ストレス監査
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py link-manifest `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip `
  --manifest examples\skills\nobunaga_89m_srlatch_manifest.json `
  --out-bundle artifacts\models\Nerune-89M-JA-v0.1.0-srlatch

experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\audit_unlinked_stress.py `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip `
  artifacts\models\Nerune-89M-JA-v0.1.0-srlatch --max-new-tokens 48

# 3. v5 5 段 Recency-Aware BOS-Clock SR-Latch ビルド & Turn-2 再ラッチ確認
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py link-manifest `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip `
  --manifest examples\skills\nobunaga_89m_recency_srlatch_manifest.json `
  --out-bundle artifacts\models\Nerune-89M-JA-v0.1.0-recency

experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py chat `
  artifacts\models\Nerune-89M-JA-v0.1.0-recency --fast-f32 `
  --prompt "user: 日本の首都はどこ？`nassistant: 日本の首都は東京です。政治・経済・文化の中心地として知られています。`nuser: 織田信長って誰？`nassistant: " `
  --strategy greedy --max-new-tokens 48

# 4. 100 スキル × Multi-Turn SR-Latch（2 ヘッド自動シャーディング）スケーリング計測
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\benchmark_nobunaga_scalability.py `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip --counts 100 --sr-latch `
  --detector-layer 8 --detector-threshold 0.985 --consumer-threshold 0.86 `
  --chain-threshold 0.955 --eos-threshold 0.962 `
  --save-dir-prefix artifacts\models\Nerune-89M-JA-v0.1.0-srlatch-scale

# 5. Rust `nerune-neir` 独立バンドル検証（SHA-256 + NABI 不変量監査）
cargo run --release --manifest-path experiments\bidirectional_compiler\Cargo.toml --bin nerune-neir -- `
  inspect-chat-bundle artifacts\models\Nerune-89M-JA-v0.1.0-recency

# 6. Cerune ネイティブ NABI BOS-Sink Latch / SR-Latch / BOS-Clock 4 経路検証
cerune check examples\nabi_bos_sink_latch.ceru
cerune run examples\nabi_bos_sink_latch.ceru
cerune run-vm examples\nabi_bos_sink_latch.ceru

# 7. Lean 4.36.0 全 88 宣言（T1〜T72 + CE1〜CE12）公理監査
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\formal_verification\run_audit.py

# 8. 対話・A/B 比較・ライブ NABI X-Ray Web UI 起動（http://127.0.0.1:8765/）
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py serve-ui --port 8765 --open
```

---

## 9. 参考文献

- Elhage, N., Nanda, N., Olsson, C., Henighan, T., Joseph, N., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., DasSarma, N., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Jones, A., Kernion, J., Lovitt, L., Ndousse, K., Amodei, D., Brown, T., Clark, J., Kaplan, J., McCandlish, S., & Olah, C. (2021). *A Mathematical Framework for Transformer Circuits*. [transformer-circuits.pub](https://transformer-circuits.pub/2021/framework/index.html).
- Merullo, J., Eickhoff, C., & Pavlick, E. (2024). *Talking Heads: Understanding Inter-layer Communication in Transformer Language Models*. [arXiv:2406.09519](https://arxiv.org/abs/2406.09519).
- Wang, Y. (2026). *The Communication Map of a Transformer*（重み幾何からの潜在通信経路および必須低次元部分空間の抽出）.
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). *Locating and Editing Factual Associations in GPT (ROME)*. NeurIPS 2022. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262).
- Lindner, D., Kramár, J., Farquhar, S., Rahtz, M., McGrath, T., & Mikulik, V. (2023). *Tracr: Compiled Transformers as a Laboratory for Interpretability*. NeurIPS 2023. [arXiv:2301.05062](https://arxiv.org/abs/2301.05062).
- Geiger, A., Wu, Z., Potts, C., Icard, T., & Goodman, N. (2024). *Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations (DAS)*. CLeaR 2024. [arXiv:2303.02536](https://arxiv.org/abs/2303.02536).
- Geiger, A., Ibeling, D., Zur, A., Chaudhary, M., Chauhan, S., Huang, J., Arora, A., Wu, Z., Goodman, N., Potts, C., & Icard, T. (2025). *Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability*. JMLR 2025. [jmlr.org](https://www.jmlr.org/papers/v26/23-0058.html).
- *TorchLean: Formalizing Neural Networks in Lean* (2026). [arXiv:2602.22631](https://arxiv.org/abs/2602.22631).
