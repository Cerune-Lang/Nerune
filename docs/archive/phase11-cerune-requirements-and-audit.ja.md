# Phase 11 実証に基づく Cerune 本体要件レポート・批判的監査総括（Phase 11a〜11h）

> [!NOTE]
> 本ドキュメントは **Phase 11a〜11h（Tokenizer・Tiny Causal LM・永続 KV-Cache・自然言語レベル因果抽出・4 層部分再合成・異 Tokenizer SEC・End-to-End 統合パイプライン）** の実装・実測・形式検証（Lean 4.36.0 累計 **79/79 宣言 clean**）から得られた実証知見に基づき、以下 3 点を厳密に整理する。
> 1. **Cerune 言語・ランタイム本体への具体的要件**（実測・実装経験に基づく優先度付き整理）
> 2. **Phase 11 全体の批判的監査**（証明済み事項・実証反例・1.3M「大阪モデル」解剖・未解決義務 `OPEN-1`〜`OPEN-6`）
> 3. **次段階（Google Colab PyTorch GPU 大規模データセット学習 → Nerune ローカル連携）への接続契約**

---

## 1. Phase 11 実装から判明した Cerune 本体への具体的要件

Phase 11a（`src/tokenizer.ceru`, `examples/tokenizer_byte_bpe.ceru`）および Phase 11c–11h の 3 言語パリティ検証を通じて、Cerune が**すでに満たしている基盤**と、自然言語 Tokenizer・Tiny LM を Cerune ネイティブで完全実行するために**不足している具体的プリミティブ**が明確になった。

### 1.1 既存 Cerune で実証済みの強み
- `string` 型、`byte_len(s: string) -> i64`（日本語・絵文字・ZWJ・結合文字・NUL 対応）、`string_concat`
- **仮想標準モジュール `std:string`（Cerune PR #345 で全 10 経路実装済み）**: `byte_at` / `byte_at_i64` / `try_byte_at` / `to_bytes` / `validate_utf8_offset` / `try_from_utf8` / `from_utf8` により、`src/tokenizer.ceru` と `examples/tokenizer_byte_bpe.ceru` でネイティブ `string` のまま UTF-8 バイト読出し・BPE 圧縮・厳密 RFC 3629 UTF-8 復元・切断トークン拒否を 4 経路一致で実行済み。さらに [`src/nn/tiny_chat_lm.ceru`](../../src/nn/tiny_chat_lm.ceru) / [`examples/native_string_lm_chat.ceru`](../../examples/native_string_lm_chat.ceru) により、**Cerune 単体での `string` 入力 → BPE → 2 層 Causal LM＋KV-Cache 自己回帰生成 → `string` 出力（「`Q:`」→「`日本`」）および途中切断 UTF-8 の fail-closed 拒否**まで 4 経路完全一致で実証済み
- 動的配列 `[i64]` / `[f64]` / `[u8]` と `array_repeat::<T>` / `array_copy_range`
- 4 実行経路（`run` / `run-mir` / `run-mir --ssa` / `run-vm`）の**バイト完全一致**（現在 **14 例題**すべて CI で自動検証済み）
- 明示状態 PRNG（`src/train/rng.ceru`：Park-Miller + Box-Muller）による言語横断決定性

### 1.2 不足している具体的プリミティブ・言語機能（優先度順）

| 優先度 | 要件カテゴリ | 具体的な不足要素（Phase 11 での実測根拠） | 期待される API / 言語仕様の方向性 |
| --- | --- | --- | --- |
| ~~**P0**~~ **解決済** | **UTF-8 バイトアクセスと厳密検証復元** | **Cerune PR #345（`std:string`）で全経路解決済み**。`src/tokenizer.ceru` に `encode_bpe_string` / `decode_bpe_to_string` を統合し、ネイティブ `string` 往復と切断 UTF-8 トークンのオフセット付き拒否を 4 経路で実証済み。 | `std:string::{byte_at, byte_at_i64, try_byte_at, to_bytes, validate_utf8_offset, try_from_utf8, from_utf8}` として確定 |
| **P0** | **可変長バッファ / 連想コンテナ** | BPE マージ表（数百〜数千ルール）と永続 KV-Cache の `append` / 検索において、固定長または全コピー前提の配列操作では $O(N^2)$ になり実用スケール（`T=128..512`, `V=512..4096`）でボトルネック化する。 | `Vec<T>` 相当の `push` / `pop` / `slice` と、決定論的イテレーションまたはキー検索可能な `HashMap<K, V>`（BPE ペア `(i64, i64) -> rank` の $O(1)$ 参照用） |
| **P1** | **構文一貫性（`else if` 等）** | Phase 11a の `release/cerune.exe` ビルドで `else if` が構文エラー（`expected LeftBrace, found If`）となり、`else { if ... }` への書き換えが必要だった。 | `else if` チェーンのフロントエンド正式サポートおよび HIR/MIR/VM 全経路での回帰テスト固定 |
| **P1** | **数値行列積（`f64` GEMM）のネイティブ / SIMD バックエンド** | Phase 8a/11c の実測より、NumPy `f64` CPU では `L=4, d=128, T=128`（625k params）が `36.36 ms/step` で動く一方、Cerune VM 上の純粋ループ行列積では桁違いのオーバーヘッドが支配的になる。 | Quantelia 側の ML 非依存 BLAS/SIMD 層（決定論的固定木リダクション付き `f64` GEMM）を Cerune ランタイムから呼び出す経路（GPU より先に CPU 実行系最適化を優先） |
| **P2** | **バイナリ I/O と SHA-256 標準組み込み** | `nerune-tiny-chat-bundle-v1`（`.npz` / 重みバイナリ + `.ntok.json`）や `.neir` 観測バンドルの読み書き・SHA-256 拘束検証を現在 Rust/Python 側で行っている。 | ファイル I/O（バイト列読込・書出）、JSON パース、SHA-256 ハッシュ計算の標準ライブラリまたは FFI 境界 |

> [!TIP]
> **GPU Compute Target の判断（Phase 8a〜11c+ の統合結論）**:
> 1.3M パラメータ純粋 NumPy `f64` オーバーナイト学習（Phase 11c+：`L=4, d=192, T=80`, 18,000 steps / 4.2 時間）により、**推論・小規模検証は CPU `f64` で十分実用的**である一方、**数百万〜数千万トークン規模の大規模学習**はローカル CPU では時間制約が大きいことが実証された。ただし Cerune 本体への GPU 導入は依然として `T >= 512, d >= 512` かつ CPU/SIMD 最適化完了後を Go 基準とし、現時点での大規模学習は **Google Colab（PyTorch GPU）で学習し、`nerune-tiny-chat-bundle-v1` 形式でローカル Nerune へ持ち帰る二段構成**が最も合理的である。

---

## 2. Phase 11 批判的監査総括

### 2.1 普遍証明済み（Lean 4.36.0：79/79 宣言 clean）

Phase 11 で新規追加された 14 定理（T50〜T63）を含め、全 **67 普遍定理 + 12 機械検証反例 = 79/79 宣言** が `sorryAx`・独自公理ゼロで検証された（`observations_formal_v0.json`）：

| Phase | Lean モジュール | 証明定理 | 厳密な主張範囲 |
| --- | --- | --- | --- |
| 11b | `TokenizerSemantics.lean` | **T50–T53** | Byte 可逆性・ID 範囲 `[4, 260)` 不変・BPE マージのバイト保存と厳密長減少による停止性・多段 BPE 保存・範囲外 / `<UNK>` 明示拒否 |
| 11d | `GenerationContract.lean` | **T54–T55** | KV-Cache と全系列再計算のステップ同値性からの自己回帰系列帰納一致・停止契約（EOS / 最大長 / 予算上限） |
| 11e | `TextCausalExtraction.lean` | **T56–T57** | 相関プローブ高一致と因果介入（IIA）の数学的非同値性・可逆 Tokenizer × 因果抽象の文字列レベル等価性 |
| 11f | `TextPartialResynthesis.lean` | **T58–T59** | 4 層（文字列／トークン／logit／自己回帰系列）の編集保存契約・独立デッドレーン構造からの $I/B$ ゼロ漏れ |
| 11g | `CrossTokenizerEquiv.lean` | **T60–T61** | 異 Tokenizer 間文字列レベル SEC の推移性・境界融合によるスパン因果等価性破綻 |
| 11h | `NaturalLanguageHLSIntegrated.lean` | **T62–T63** | End-to-End 自然言語 Neural HLS 統合健全性（抽出→編集→部分再合成→KV-Cache 生成→Detokenize の文字列保存）および fail-closed 拒否健全性（CE12 暗記・不正 UTF-8） |

### 2.2 実証反例・限界の正直な記録（過大主張の防止）

1. **実テキスト版 CE12 ショートカット過学習（1.3M「大阪モデル」解剖：Phase 11c+ / 11g）**:
   - `L=4, d=192, H=4, d_ff=384, T=80, V=260`（1,297,412 params）を 18,000 steps（14.3M tokens）学習した結果、訓練都市（8 種）に対するスパン交換は `100%` 正解した一方、未見都市（「金沢」「広島」「福岡」）に対しては **16 ヘッドすべての最大 Attention が `1.568e-16`（事実上ゼロ）** となり「大阪」へ崩壊（`rejected_classification_shortcut_ce12`）。
   - 相関指標や訓練精度だけでは「文脈コピー回路」と「閉集合分類ショートカット」を区別できず、**未見エンティティに対する因果介入（IIA）が不可欠**であることを実モデルで裏付けた。
   - 同時に、最終層 FFN の予約デッドレーン `idx=383` は 18,000 steps / 14.3M tokens の勾配更新を経ても **ビット完全 `0.0` で無傷保持**されることも確認した。
2. **相関プローブの偽陽性（Phase 11e）**:
   - 暗記モデル（CE12）は相関線形プローブ `95.8%`（汎化モデルの `81.2%` より高値）を示したにもかかわらず、因果スロット IIA `63.0%`・制御 `48.1%` に崩壊し明示拒否された。
3. **学習済み密モデルへの直接編集の限界（Phase 11f）**:
   - 逆合成 Model A'＋最終層デッドレーンでは $E/I/B$ すべて `100.0%`・$I/B$ logit 差分 `0.0` を達成した一方、学習済み密 Model B への直接レーン編集は $E$ `65.2%`・$I$ logit ドリフト `20.89`、Fine-tuning（40 step）は $I$ `24.7%`・$B$ `26.5%`・logit 差分 `48.18` と破滅的忘却を起こした。
4. **BPE 境界融合による構造破綻（Phase 11g）**:
   - 接頭辞 BPE（`len=7`）と Byte（`len=8`）は文字列レベル SEC `100.0%` で等価証明できた一方、キーと値の境界を跨ぐ BPE 融合（`"ab" -> 261`, `len=6`）では精度が `26.3%` へ破綻することを反例として固定した。
5. **Phase 11h End-to-End 統合パイプライン実測（`observations_phase11h.json`）**:
   - 抽出済み Model B（`utf8_text_acc=99.375%`, `slot_causal_iia=100%`, `das_query_bottleneck_iia=95.3125%`）→ 事前凍結 $(E=33, I=127, B=71)$ 部分再合成 → 4 層保存契約（$E/I/B$ 文字列 `100%`・$I/B$ logit 差分 `0.0`・自己回帰系列 `100%`）→ KV-Cache 差分 `1.421e-14` → Rust `nerune-neir` 実 CLI（`verify_valid=True`, `content_digest_verified=True`, `max_abs_err=3.464e-14`）→ `nerune-tiny-chat-bundle-v1` 保存・復元一致 → fail-closed 制御（CE12 拒否・不正 UTF-8 拒否）を一気通貫で実証した。

### 2.3 未解決の証明義務（Open Proof Obligations：`OPEN-1`〜`OPEN-6`）

- **`OPEN-1`**: Cerune 実 HIR/Source 意味論と NEIR 抽象構文の完全な形式対応
- **`OPEN-2`**: Mathlib による超越関数（$\exp, \tanh, \text{erf}$ 等）および導関数の具体インスタンス証明
- **`OPEN-3`**: `FloatLib Binary 11 52` による IEEE-754 `f64` 丸め誤差の形式上界
- **`OPEN-4`**: Cerune 4 実行経路（IR / MIR / SSA / VM）間の `f64` 普遍等価性
- **`OPEN-5`**: 一般多層 $L \ge 2$ ネットワークの逆抽出標準形の一意性・完全性
- **`OPEN-6`**: 各ホスト言語（Python / Rust / Cerune）の RFC 3629 UTF-8 バイトエンコーダ／デコーダ実装と Lean 4 抽象バイト列仕様の精錬対応

---

## 3. 次段階（Google Colab PyTorch GPU 大規模学習 → Nerune モデル確立）への接続契約

Phase 11a〜11h の完了により、**学習エンジン（PyTorch GPU）と検証・編集・推論エンジン（ローカル Nerune）を疎結合につなぐ標準契約**がすでに整っている：

1. **Tokenizer 契約（`nerune-tok-v1` / `tokenizer.ntok.json`）**:
   - SHA-256 ダイジェスト付きで Python・Rust・Cerune が完全一致。Colab 側で学習した Byte または決定論的 BPE 語彙をそのまま持ち帰れる。
2. **モデルバンドル契約（`nerune-tiny-chat-bundle-v1`）**:
   - `manifest.json`（ハイパーパラメータ・予約デッドレーン番号・SHA-256 署名）+ `weights.npz`（`f64` または `f32 -> f64` 昇格変換済み重み）+ `tokenizer.ntok.json`。
   - 構造は標準 Pre-Norm Multi-Layer Causal Transformer（GPT-2 重み共有オプション＋最終層 FFN 予約デッドレーン対応）。
3. **持ち帰り後の Nerune 監査パイプライン**:
   - Colab で大規模・高多様性データセットを用いて学習したチェックポイントを `nerune-tiny-chat-bundle-v1` としてエクスポート → ローカル Nerune で読み込み → `TinyChatSession` 対話確認・未見エンティティ因果介入（CE12 過学習検査）・予約デッドレーン編集・NEIR v2 出力を一貫して実行できる。
