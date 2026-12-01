# Phase 11 研究ロードマップ・実現可能性と批判的整理：Tokenizer・Tiny Language Model・自然言語レベルの Neural HLS

> [!IMPORTANT]
> 本ドキュメントは **Phase 11a〜11h（Tokenizer・Tiny Causal LM・永続 KV-Cache・自然言語レベル因果抽出・4 層部分再合成・異 Tokenizer SEC・End-to-End 統合パイプライン）** の設計・批判的評価・完了実績をまとめたロードマップである。**Phase 11a〜11h はすべて完了済み**であり、累計 **67 普遍定理（T1〜T63）+ 12 機械検証反例（CE1〜CE12）= 79/79 宣言 clean**、Python **80 テスト**、Rust **35 テスト**、Cerune **13 例題 × 4 経路** が検証済みである。実測に基づく Cerune 本体要件および批判的監査総括は [Phase 11 Cerune 要件・批判的監査レポート](phase11-cerune-requirements-and-audit.ja.md) を参照。

---

## 1. 既存資産の棚卸しと依存関係

Phase 11 の各構成要素に対し、既存リポジトリ（Nerune / Cerune / Quantelia）で再利用できる資産と不足している要素を整理する。

| 構成要素 | 既存資産（利用可能） | 不足・新規開発が必要な要素 |
| --- | --- | --- |
| **Transformer 本体** | `phase8b_multilayer_causal_lm.py`（Pre-Norm Multi-Layer Causal Transformer LM + 解析的逆伝播 + Adam）、`src/nn/transformer.ceru`、`phase6b` KV-Cache プロトタイプ | 永続 KV-Cache の Prefill / Decode 分離 API、サンプリング（Greedy / Temperature / Top-k / Top-p）、モデル＋Tokenizer の一体保存・復元 |
| **決定論的 PRNG** | `src/train/rng.ceru`（明示状態 Park-Miller + Box-Muller）、Python/Rust 側シード固定 | 言語横断（Python / Rust / Cerune）でビット一致するサンプリング用 PRNG 契約 |
| **NEIR / 資源予算** | NEIR v2 `tensor_graph`、`nerune-neir` CLI（SHA-256 署名・検証・評価）、Phase 10c 資源コストモデル | Tokenizer 仕様のシリアライズ形式（例：`.ntok.json`）・SHA-256 署名と NEIR / モデルとの紐付け |
| **因果抽出・編集・移植** | Phase 9a/9b（ヘッド役割発見・DAS 直交部分空間分解・CE12 暗記拒否）、Phase 10e–10h（SEC・部分再合成・回転基底移植・統合パイプライン） | 複数トークンに跨る自然言語スパンに対する因果介入・編集契約（文字列／トークン／logit／生成系列の 4 層保存契約） |
| **Cerune 言語機能** | `string` 型、`byte_len(s: string) -> i64`（日本語・絵文字・結合文字・NUL 対応）、`string_concat`、固定長配列 `[T; N]`、`u8`/`i64`、4 経路（IR/MIR/SSA/VM）一致 | **`string` からの 1 バイト読出し（`byte_at` 等）、UTF-8 検証付きバイト列→`string` 復元、動的配列・辞書（ハッシュマップ）**（実測に基づき Cerune 本体への要望として整理する） |
| **Lean 4 検証基盤** | `NeruneVerify`（Lean 4.36.0、外部依存ゼロ、65/65 宣言 clean） | Tokenizer 可逆性・BPE マージ保存・停止性・範囲安全・トークナイザ横断等価性の抽象定理（実装依存の境界は `OPEN-*` として分離） |

---

## 2. 先行研究との位置づけ（接地済み参照のみ）

Phase 11 で直接関係する確立された先行研究は次のとおり（`REFERENCES.md` 既存の Vaswani et al. 2017、Elhage et al. 2021、Olsson et al. 2022、Geiger et al. 2024/2025、Meng et al. 2022 ROME、Lindner et al. 2023 Tracr に加えて）：

1. **Byte-Level / Subword Tokenization**:
   - Gage (1994), *A New Algorithm for Data Compression*（BPE の原型）
   - Sennrich, Haddow, and Birch (2016), *Neural Machine Translation of Rare Words with Subword Units*（NLP 向け BPE）
   - Radford et al. (2019), *Language Models are Unsupervised Multitask Learners*（GPT-2 の Byte-level BPE：未知語ゼロ・UTF-8 バイト可逆性の基礎）
2. **Decoding / Sampling**:
   - Fan, Lewis, and Dauphin (2018), *Hierarchical Neural Story Generation*（Top-k sampling）
   - Holtzman et al. (2020), *The Curious Case of Neural Text Degeneration*（Nucleus / Top-p sampling）
3. **Model Editing & Causal Abstraction（Phase 11e–11g の比較対象）**:
   - Meng et al. (2022), *Locating and Editing Factual Associations in GPT (ROME)*（単発知識編集の比較基準。Nerune は $(E, I, B)$ 事前凍結・厳密ゼロ漏れ境界・CE10/CE11 制御と対比する）
   - Geiger et al. (2024 DAS / 2025 Causal Abstraction)（相関的プローブと因果的アルゴリズム認定の厳密分離）

> [!NOTE]
> Phase 11 は「既存 LLM の大規模再現」ではなく、**Tokenizer を含む計算体系全体を意味保存・可逆性・因果介入・形式契約の対象として扱う**点に研究上の独自性がある。

---

## 3. 実現可能性の批判的評価と技術的限界（事前に明示するリスク）

### 3.1 CPU `f64` での学習スケール制約（Phase 11c）
- Phase 8a/8b の実測より、NumPy `f64` CPU での 1 ステップ推論は `L=4, T=128, d=128` で約 `17.3 ms` だが、**語彙数 $V$ の増大**（`V=260` バイト語彙〜`V=512..1024` BPE）により最終 LM Head（`[B, T, d] @ [d, V]`）と Softmax/CE の計算量が支配的になる。
- **現実的な研究スケール**:
  - まず `L=2, d=64, H=2, T=64, V=260`（Byte）および `V=384..512`（小規模 BPE）で検証し、学習・検証スループット（tokens/sec、メモリ、FLOPs）を実測したうえで `L=4, d=128, T=128` へ拡張する。
  - 大規模自然言語理解は対象外とし、**文書・会話単位で厳密分離された限定ドメイン（定型 QA・名前/属性記憶・簡単な算術・記号ルール）**で実験する。

### 3.2 Tokenizer の形式検証と UTF-8 境界（Phase 11a/11b）
- **重要な落とし穴**:
  - 不正 UTF-8 バイト列（サロゲート半端 `0xED 0xA0..0xBF`、過長符号化 `0xC0 0xAF`、範囲外 `> U+10FFFF`、途中切断シーケンス）を黙って `U+FFFD` に置換すると `decode(encode(x)) == x` の可逆契約が壊れる。**必ず明示拒否（エラー返却）**とする。
  - BPE の**マージ決定性**: 同率頻度のペアに対するタイブレーク規則（例：辞書順最小 `(left_id, right_id)`）と、適用時の優先順序（学習時のマージ順位 `rank` 最小ペアを左から貪欲適用）を仕様として固定しないと Python / Rust / Cerune で分割が食い違う。
  - **特殊トークン（BOS/EOS/PAD）の混入問題**: 生テキスト中に `"<EOS>"` のような文字列が来た場合、特殊トークン ID として誤解釈しない設計（バイト空間と特殊 ID 空間の完全分離）が必須。
  - **Lean 4 と実装の分離**: Lean 4 では「バイト列↔トークン列の可逆性・BPE マージ展開のバイト保存・停止性（各マージで系列長が厳密減少）・ID 範囲不変条件」を普遍証明し、UTF-8 バイトエンコーダの OS/言語ライブラリ依存部分は未証明義務として明示分離する。

### 3.3 自然言語モデルへの直接編集 vs 逆合成後再合成（Phase 11f）
- Phase 9b/10f で確立したとおり、**通常の勾配学習モデル（密な回転表現＋最終 LN あり）への直接重み編集**では、CE10（最終 LN の語彙間結合）・CE11（中間層編集の下流波及）・表現の重ね合わせ（superposition）により、**ビット完全 `0.0` の不変集合 $I$ 保持は一般に成立しない**。
- したがって Phase 11f では以下を**厳密に区別・並列比較**する：
  1. **逆合成 → 再合成（Model B → S2 → Model A' + Dead Lane 編集）**: 理論上 `0.0` 漏れが成立する領域
  2. **学習済みモデルへの直接編集（最終層 Dead Lane / ランク 1 編集）**: 漏れ量（logit 差分・生成系列変化率）を実測し、限界を反例として保存
  3. **比較ベースライン**: Fine-tuning（勾配更新による忘却・漏れの実測）および外部ルールベース上書き

### 3.4 異なる Tokenizer 間の意味等価性と移植の限界（Phase 11g）
- **トークン境界の非整合（Tokenization Boundary Mismatch）**:
  - Byte Tokenizer では `"Alice"` が 5 トークン、BPE では 1〜2 トークンになるため、**トークン位置 $t$ ごとの 1 対 1 logit 比較や単一時刻の隠れ状態スワップは原理的に定義できない**。
  - したがって Phase 11g の等価性定義は、**復号後文字列 $f_{\text{str}}(s) = \text{decode}(\text{gen}(M, \text{encode}(s)))$** および **文字列レベル共通仕様 $S_{\text{str}}$**、さらに **スパン単位の因果介入（複数トークンに跨る値スパンの置換）** に基づく必要がある。
  - **非成立条件の明示**: トークン境界が意味単位（単語・数値桁）を分断する BPE 語彙（例：`"12"` が 1 トークンで `"1"`+`"3"` が 2 トークン）では、算術や文字コピーの内部回路構造が本質的に異なるため、単純な 1 対 1 回路移植は失敗し得る。これも反例として記録する。

---

## 4. 研究上の主要な問い（Phase 11 Research Questions）

- **RQ11-1（Tokenizer 可逆性と 3 言語一致）**: UTF-8 Byte Tokenizer および決定論的 BPE において、Python・Rust・Cerune の 3 実装は日本語・絵文字・結合文字・NUL・不正 UTF-8 を含む全テストケースでバイト完全一致し、Lean 4 の抽象可逆契約を満たせるか？
- **RQ11-2（KV-Cache 自己回帰等価性）**: Prefill/Decode 分離＋永続 KV-Cache は、キャッシュなし全系列再計算と `<= 1e-12` で一致し、決定論的 PRNG 下で生成系列が 100% 再現可能か？
- **RQ11-3（実テキストでの因果抽象境界）**: 限定ドメインの実テキスト学習済み Tiny LM において、相関的表現ではなく **因果介入（IIA）で認証可能なアルゴリズム回路**（コピー・連想想起・固有情報保持）はどこまで抽出でき、どこで暗記（CE12 相当）と分離できるか？
- **RQ11-4（自然言語レベルの部分再合成と漏れ比較）**: 文字列／トークン／logit／生成系列の 4 層保存契約において、直接編集・逆合成後再合成・Fine-tuning・外部ルールの間で $(E, I, B)$ の精度と漏れはどう異なるか？
- **RQ11-5（Tokenizer 横断の意味等価性）**: 異なる Tokenizer（Byte vs BPE、異なる語彙数）と異なるモデル構造（幅・深さ・基底）を跨いで、文字列レベルの共通仕様 $S_{\text{str}}$ による SEC と意味移植はどこまで成立し、どこで破綻するか？

---

## 5. Phase 11 段階的ロードマップ（5 段階サイクル厳守）

全フェーズを従来どおり **① Python 理論・検証 → ② Rust / Cerune 独立実装・差分テスト → ③ Lean 4 形式検証 → ④ 独立批判的監査 → ⑤ 修正・回帰・CI 固定** の順で進める。

| Phase | 状態 | テーマ | 主な成果物・検証基準 |
| --- | --- | --- | --- |
| **11a** | **完了** | **Tokenizer の設計・実装（UTF-8 Byte + 決定論的 BPE）** | `nerune-tok-v1` 仕様で Python（`phase11a_tokenizer.py`）・Rust（`src/tokenizer.rs`）・Cerune（`src/tokenizer.ceru`, `examples/tokenizer_byte_bpe.ceru`）の 3 言語独立実装を完了。特殊トークン（0..3）とバイト空間（4..259）の完全分離、日本語・英語・絵文字・ZWJ・結合文字（NFD/NFC 無損失保存）・NUL 対応、厳密 RFC 3629 UTF-8 不正入力＆不正 ID の明示拒否、決定論的 BPE 学習・エンコード、Python⇄Rust 間の **SHA-256 バイト完全一致**（Byte `e108e492...` / BPE 32 merges `70c5dc3d...`）および Cerune 4 経路一致を確認 |
| **11b** | **完了** | **Tokenizer の意味論・形式検証・Differential Testing** | Lean 4 にて **T50（Byte 可逆性＋ID 範囲 `[4, 260)` 不変）・T51（BPE マージのバイト保存＋厳密長減少による停止性）・T52（多段 BPE 復号保存）・T53（範囲外／`<UNK>` 明示拒否）** を普遍証明（累計 **69/69 宣言 clean：57 定理 + 12 反例**、実装依存の RFC 3629 UTF-8 検証器等は `OPEN-6` として明示分離）。Python（`phase11b_tokenizer_differential.py`：多言語 800 往復・不正 UTF-8 60 件・不正 ID 10 件）と Rust（`tokenizer_tests.rs`：多言語 483 往復・不正 UTF-8 40 件）でランダム PBT/Fuzzing を完了 |
| **11c** | **完了** | **Tiny Causal Language Model（実テキスト学習・ベンチマーク）** | 文書・会話単位の厳密分割＋重複監査（`audit_dataset_split`: 重複 0・未見エンティティ分離）付き日英限定ドメインデータセット（76 train / 28 val）で `L=2, d=64, H=2, T=64` の CPU `f64` 複数シード学習を実施（`phase11c_tiny_causal_lm.py`）。Byte（`V=260`）は `val_acc 54.9% / 56.7%`（PPL `21.6 / 24.3`）、一方 BPE-64（`V=324`）は小データで訓練側固有名詞を単一トークン化するため未見エンティティで `val_acc 22.4% / 24.4%` と過学習傾向を示す実証的対比を観測（かつ 45 step 小規模学習では未見エンティティの文脈コピーより訓練側固有名詞の暗記が先行する CE12 的挙動を確認）。CPU `f64` 推論スケーリングは `L=2,d=64,T=64` で `4.13 ms`（`15,491 tok/s`）、`L=4,d=128,T=128`（`625k` params）でも `36.36 ms`（`3,521 tok/s`）と CPU で十分実用的であることを実測 |
| **11c+** | **完了（過学習反例を観測）** | **大規模 1.3M パラメータ純粋 NumPy `f64` オーバーナイト学習** | `L=4, d=192, H=4, d_ff=384, T=80, Byte V=260`（**1,297,412 params / 10.38 MB `f64`**、最終層 FFN 末尾レーン `383` 予約凍結）を 18,000 steps（**4.2 時間 / 14.3M tokens**）完走（`phase11c_plus_overnight_lm.py`, `observations_phase11c_plus_overnight.json`）。`train_loss 5.559 -> 0.138`（`train_acc 94.9%`）・KV-Cache 誤差 `4.97e-14` を確認した一方、訓練エンティティ候補数が少数（日本語都市 8 種等）だったため、未見都市（「金沢」「広島」）に対して訓練側の頻出都市（「大阪」）を返す **実テキスト版 CE12 ショートカット過学習**（`val_loss 1.769 -> 4.333`, `val_exact_ans 7.8%`, ただし `mode=B -> ok` は 100% 正解）を実証観測。大規模データセット学習（Colab GPU 連携）および高エントロピー合成エンティティの必要性を裏付けた |
| **11d** | **完了** | **自己回帰生成・会話インターフェース（Nerune Tiny Chat）** | 永続多層 KV-Cache（`kv_prefill` / `kv_decode_step` 分離）、Cerune 互換 Park-Miller 決定論的 PRNG、Greedy / Temperature / Top-k / Top-p サンプリング、EOS・最大長・文脈長・KV メモリ予算停止契約、`TinyChatSession`、SHA-256 拘束バンドル保存・復元を実装（`phase11d_tiny_chat.py`）。KV-Cache 有無での logit 最大差分 **`1.42e-14`**（`<= 1e-12`）、サンプリング完全再現、リロード後完全一致、改ざん・予算超過拒否を確認。Lean 4 定理 **T54–T55**（累計 **71/71 宣言 clean：59 定理 + 12 反例**） |
| **11e** | **完了** | **自然言語レベルの意味抽出（S0/S1/S2 + 因果介入）** | UTF-8 Byte Tokenizer（`V=260`・GPT-2 重み共有 `w_lm = tok_emb.T`）上で実テキスト連想想起モデル（`phase11e_text_semantic_extraction.py`）と 48 文書過学習暗記モデル（実テキスト CE12）を対比。汎化モデルは未見 UTF-8 正解率 **`100.0%`**・スロット因果 IIA **`100.0%`**・非一致スロット制御 **`100.0%`**・局在化読出し部位の rank-5 DAS 直交部分空間 IIA **`96.9%`** で S2 認定（`certified`）。一方、暗記モデル（CE12）は訓練データ上で正解率 **`100.0%`** かつ相関線形プローブ **`95.8%`**（汎化モデルの `81.2%` より高相関！）を示すにもかかわらず、因果スロット IIA `63.0%`・非一致スロット制御 `48.1%` へ崩壊し明示拒否（`rejected`）。Lean 4 定理 **T56（相関プローブと因果介入の数学的非同値性）・T57（可逆 Tokenizer × 因果抽象の文字列レベル等価性）** を証明（累計 **73/73 宣言 clean：61 定理 + 12 反例**） |
| **11f** | **完了** | **自然言語モデルの部分再合成（4 層保存契約と比較実験）** | 事前凍結 $(E, I, B)$（$B$ はトリガ文字 `'c'` が非一致値・キーとして出現する最難関境界集合）上で、文字列／トークン／logit／自己回帰生成系列の 4 層保存契約を 4 手法で定量比較（`phase11f_text_partial_resynthesis.py`）：① 逆合成 Model A'＋最終層デッドレーン（勾配 0 回）：$E/I/B$ すべて **`100.0%`**・$I/B$ logit 差分 **`0.0`**・生成系列保存 **`100.0%`**、② 学習済み密 Model B への直接レーン編集（勾配 0 回）：$E$ `65.2%`・$I$ `99.4%`・$I$ logit ドリフト `20.89`（密表現の限界を実証）、③ Fine-tuning 40 step：$E$ `100.0%` に対し $I$ `24.7%`・$B$ `26.5%`・logit 差分 `48.18` と破滅的忘却、④ 外部ルール後処理：$E/I/B$ `100.0%` だが重み未変更。Lean 4 定理 **T58–T59**（累計 **75/75 宣言 clean：63 定理 + 12 反例**） |
| **11g** | **完了** | **異なる Tokenizer 間の意味等価性と意味移植** | Byte（`V=260, len=8, L=2, d=20`）vs 接頭辞 BPE（`V=261, len=7, L=3, d=24`, 平均保存直交回転基底 $Q$）に対し、トークン ID や logit の直接比較を使わず文字列レベル SEC＋スパン因果介入で **`equivalent=True`・文字列一致率 `100.0%`・スパン因果 IIA/制御 `100.0%`** を実証（`phase11g_cross_tokenizer_sec.py`）。一方、キーと値を跨ぐ BPE 融合（`"ab" -> 261`）では系列長が `7 -> 6` へ縮退し精度 `26.3%` へ破綻する境界反例を確認。さらに同一フレームワークで **1.3M「大阪モデル」** を解剖し、訓練都市スパン交換 `100%`（東京/大阪/京都/札幌） vs 未見都市 `0%`（金沢/広島/福岡→大阪）・16 ヘッド全 Attention `1.57e-16`・予約デッドレーン `idx=383` 無傷（`0.0`）を `observations_phase11g.json` に記録。Lean 4 定理 **T60–T61**（累計 **77/77 宣言 clean：65 定理 + 12 反例**） |
| **11h** | **完了** | **自然言語 End-to-End 統合パイプラインと批判的監査** | `自然言語 → Tokenizer → Transformer → 因果抽出（S2 認定）→ 事前凍結 (E,I,B) 部分再合成 → 4 層保存契約（E/I/B 文字列 100%、I/B logit 差分 0.0、自己回帰系列 100%）→ KV-Cache 生成（差分 1.42e-14）→ Rust nerune-neir 実 CLI（verify_valid=True, content_digest_verified=True, max_abs_err=3.46e-14）→ バンドル保存復元一致` の一気通貫統合および fail-closed 制御（CE12 暗記拒否・不正 UTF-8 拒否）を実証（`phase11h_nl_hls_integrated.py`, `observations_phase11h.json`）。Lean 4 統合定理 **T62（End-to-End 自然言語 Neural HLS 健全性）・T63（fail-closed 拒否健全性）** を証明（累計 **79/79 宣言 clean：67 定理 + 12 反例**）。実証に基づく Cerune 本体要件・監査総括を [phase11-cerune-requirements-and-audit.ja.md](phase11-cerune-requirements-and-audit.ja.md) に確定 |
