# 88.7M「織田信長モデル」（`Nerune-89M-JA-v0.1.0`）解剖・多トークン Neural Linker 実証レポート

> [!IMPORTANT]
> **ライセンス境界に関する注記**:
> `Nerune-89M-JA-v0.1.0`（愛称：**織田信長モデル**）は Stage 1 事前学習に日本語 Wikipedia（`wikimedia/wikipedia` `20231101.ja`、CC BY-SA 4.0）、Stage 2 会話 SFT に `kunishou/databricks-dolly-15k-ja` を用いて Google Colab NVIDIA L4 上で学習されたローカル実験モデルである。
> モデル重み（`artifacts/models/Nerune-89M-JA-v0.1.0.zip` およびリンク済み派生バンドル `artifacts/models/Nerune-89M-JA-v0.1.0-linked/`）は `.gitignore` 対象とし、本リポジトリ（`MIT OR Apache-2.0`）には**一切コミットせず**、本ドキュメントには測定記録・構造解析知見・再現コマンドのみを記載する。

---

## 1. モデル基本仕様と学習結果

| 項目 | 実測値 |
| --- | --- |
| 正式名称 / 愛称 | `Nerune-89M-JA-v0.1.0` / **織田信長モデル** |
| スキーマ | `nerune-tiny-chat-bundle-v1`（`storage_dtype = float32`） |
| 構成 | $L = 12,\; d_{\text{model}} = 768,\; H = 12,\; d_{\text{ff}} = 3072,\; T = 512,\; V = 4356$（BPE 4096 merges, `tie_weights = true`） |
| 実効ユニークパラメータ数 | **88,723,716**（約 88.7M） |
| Tokenizer SHA-256 | `sha256:eb24ea5aa6afc5e2aa22693b047b5d8466f2e7bba66be1baa175f34f9fab490b` |
| 元重み SHA-256 | `sha256:304f8c0cbedc92a7ccb1b6eed5de3cb22b56ed3a1b423c4ec5b93d99d6e334f1` |
| 予約デッド FFN レーン（`L11` `idx=3071`） | **`max|w1| = 0.0, b1 = 0.0, max|w2| = 0.0`（全学習工程を通じてビット完全 `0.0` 無傷生還）** |
| Stage 2 SFT 学習環境・速度 | NVIDIA L4（`40,924 tok/s`、1,200 steps / 19.66M tokens） |
| Stage 2 検証指標 | 最良 step 1000: `val_loss = 2.3957, val_ppl = 10.98, val_token_acc = 51.88%`／最終 step 1200: `val_loss = 2.5523, val_ppl = 12.84, val_token_acc = 48.97%` |
| ローカル純粋 NumPy CPU 推論速度 | 読込 **0.57 秒**、生成 **37〜56 tok/s**（`FastF32CausalLM`・PyTorch 不要） |

---

## 2. 1.3M「大阪モデル」との比較・全 144 ヘッド機械的解剖

12 層 × 12 ヘッド = 144 ヘッドのスキャンにより、**初期層 Previous-Token Head → 中層 Induction Copy Head** という教科書的な 2 段階誘導回路と BOS-Sink Head が自然創発していることを確認した。

| 回路タイプ | 上位ヘッド（実測スコア） |
| --- | --- |
| **Previous-Token Head** | **`L0H2` (0.8794)**, `L3H9` (0.8736), `L4H9` (0.8728), `L4H4` (0.4330), `L5H1` (0.2369) |
| **Induction Copy Head** | **`L6H1` (0.3122)**, `L7H9` (0.2765), `L8H11` (0.2484), `L5H8` (0.2267), `L9H11` (0.2040) |
| **BOS-Sink Head** | **`L7H10` (0.9171)**, `L8H11` (0.8569), `L2H3` (0.8172), `L7H3` (0.7791), `L3H8` (0.7043) |

### 2.1 未見エンティティ CE12 監査の劇的な変化

| モデル | 未見エンティティへの最大 Attention | 出力挙動 |
| --- | --- | --- |
| **1.3M「大阪モデル」**（Phase 11c+） | `1.568e-16`（全 16 ヘッド実質ゼロ） | 完全暗記崩壊（未見都市すべて「大阪」へ崩壊） |
| **88.7M「織田信長モデル」** | **`0.9925`（`L7H4`: `オ風`）** / **`0.9850`（`L7H8`: `ミレナ`）** / `0.3768`（`L11H1`: `Vtan`） | Attention は未見エンティティをほぼ 100% 捕捉。ただし 65M 事前学習規模のため OV 読み出しが Wikipedia 高頻度語へ引っ張られ `オ光の出身地はオオカミ。` となる準誘導コピー段階 |

### 2.2 単一ヘッド（1/144 = 0.7%）因果アブレーション実験

| ゼロ化したヘッド | 挨拶チャット（`こんにちは！今日はいい天気ですね。`） | 文脈コピー（`メモ: オ光の出身地はオ風です。質問: オ光の出身地は？`） |
| --- | --- | --- |
| ベースライン（無改変） | `こんにちは、今日はいい天気ですね！今日はいい天気ですね` | `オ光の出身地はオオカミ。` |
| **`L0H2`（Prev-Token 0.879）** | **`spinininininininini inin`（言語完全崩壊）** | **`"オオオオオオオオオオオオオオオオオオオ`（完全崩壊）** |
| **`L7H4`（UnseenAttn 0.993）** | 流暢な日本語を維持 | `オ光の出身地は` プレフィックスコピーが消失し `オオカミ` へ直落 |
| **`L6H1`（Induction 0.312）** | 流暢な日本語を維持（語尾のみ `だ！` へ変化） | 同上（`オオカミ` へ直落） |
| **`L7H10`（BOS-Sink 0.917）** | 流暢な日本語を維持 | 同上（`オオカミ` へ直落） |

> [!NOTE]
> 全 144 ヘッドのうち **`L0H2` たった 1 本をゼロ化しただけでモデル全体の日本語生成が完全崩壊** したことは、隣接 UTF-8 / BPE トークン構造を担う背骨回路が 1 ヘッドに強く局在している因果的証拠である。一方、`L7H4` / `L6H1` は一般会話の流暢さを壊さずに文脈プレフィックス参照に特化していた。

---

## 3. 実 88.7M モデルへの多トークン Neural Linker 実証（別バンドル分離運用）

元の `.zip` は一切変更せず、64 アライン固定プール（`d_ff: 3072 -> 3328`、予約デッドレーン計 257 本）を確保した別バンドル `artifacts/models/Nerune-89M-JA-v0.1.0-linked/` を作成し、**勾配更新ゼロ**で 5 本の長文日本語フレーズ＋`<EOS>` を同時リンクした（全 155 レーン使用・残り 102 レーン空き、全ペア最大コサイン類似度 **`0.87951 <= Theorem T68 上限 0.98005`**）。

### 3.1 リンク前後比較（全 5 フレーズとも `greedy`・`top_p=0.9, T=0.7` 双方で `<EOS>` 停止・完全一致）

| シンボル | 使用レーン | リンク前（素の織田信長モデル） | リンク後（`Nerune-89M-JA-v0.1.0-linked`） |
| --- | :---: | --- | --- |
| `fact::japan_capital` | 27 (`3071..3097`) | `日本の首都は日本です。` | `日本の首都は東京です。政治・経済・文化の中心地として知られています。` |
| `fact::nobunaga` | 27 (`3098..3124`) | `織田信長は、織田信長が織田信長に帰る前に、織田信長に移住しました。`（`top_p`）／`織田信長に帰還した後…`（`greedy`） | `織田信長は戦国時代の武将で、天下統一の基礎を築きました。` |
| `fact::photosynthesis` | 46 (`3125..3170`) | `光合成は、非常に重要な方法です。光合成の方法としては…` | `光合成は、植物が太陽の光エネルギーを使って二酸化炭素と水から栄養分と酸素を作る働きです。` |
| `skill::nerune_identity` | 25 (`3171..3195`) | `私は私の名前と特徴をしています。…` | `私はNeruneで学習された89Mパラメータの日本語モデルです。` |
| `skill::cerune_intro` | 30 (`3196..3225`) | — | `Ceruneは決定論的実行と形式検証を重視したプログラミング言語です。` |

### 3.2 固定プール（64 アライン）による OpenBLAS `float32` ビット完全 `0.0` 非干渉の実証

- **非 64 倍数への動的拡張時（`d_ff: 3072 -> 3110`）**: 全新規レーンの活性化が厳密 `0.0` であるにもかかわらず、OpenBLAS `SGEMM` の AVX2 タイリング加算順序の変化により無関係プロンプトへ **`1.9e-06`（float32 の 1〜2 ULP）** の微小ドリフトが発生することを発見した。
- **固定 64 アラインプール（`d_ff = 3328` 固定）上での 5 フレーズ（155 レーン）リンク**:
  - `Greeting` / `TokyoPop` / `Programming` / `MtFuji` の全 4 制御プロンプトで **`max_abs_logit_diff = 0.0e+00`（ビット完全ゼロ）** を達成した。
  - これにより、Issue #3（Semantic Allocation）の **`Reserve`（学習前または固定アラインプール事前予約）** の工学的必然性が実機で裏付けられた。

### 3.3 2 段階しきい値（`entry=0.78, chain=0.85`）による口語・短縮形言い換え汎化（自己同期アトラクタ現象）

基準プロンプト `user: 日本の首都はどこですか？特徴も簡単に教えてください。\nassistant: ` の 10 トークン連鎖に対し、各ステップの 768 次元残差コサイン類似度を実測した：

| 入力バリエーション | Step 0 `cos` | Step 0..9 最小 `cos` | `entry=0.78 / chain=0.85` での出力 | 制御プロンプト差分 |
| --- | :---: | :---: | --- | :---: |
| 完全一致 | `1.0000` | `1.0000` | `日本の首都は東京です。` (`eos`) | — |
| 1 文字違い（`も` → `を`） | `0.9970` | `0.9970` | `日本の首都は東京です。` (`eos`) | — |
| 短縮形（`日本の首都はどこですか？`） | `0.8048` | `0.8048`（Step 2 で `0.9819` へ急上昇） | **`日本の首都は東京です。`** (`eos`) | — |
| 口語（`日本の首都ってどこ？`） | `0.8227` | `0.8227`（Step 2 で `0.9806` へ急上昇） | **`日本の首都は東京です。`** (`eos`) | — |
| 同トピック別質問（`東京の人口はどのくらいですか？`） | `0.5950` | — | `東京の人口は約380万人です。` (`eos`) | **`0.0e+00`** |
| 無関係（挨拶・科学・プログラミング・富士山） | `0.455〜0.573` | — | 元の出力を完全維持 | **`0.0e+00`** |

> [!TIP]
> **自己同期アトラクタ（Self-Synchronizing Chain）**: 短縮形・口語プロンプトは Step 0 で `cos = 0.80〜0.82` とやや離れているが、Step 0 が発火して 1 トークン目（`日本`）が生成されると、Step 1 で `0.89`、Step 2 で **`0.98`** まで急速に基準軌道へ吸い込まれる。そのため **入口のみ緩め（`0.78`）・連鎖中は厳格（`0.85+`）** の 2 段階しきい値で、言い換え汎化と別質問ゼロ漏れ（`0.0e+00`）を両立できた。

---

## 4. 全く同じ結果を再現する厳密コマンド（Windows PowerShell / Bash）

> [!WARNING]
> **ローカル実行で出力がずれる主な 3 原因**:
> 1. **改行エスケープの違い**: Windows PowerShell で `"\n"` と書くと **2 文字リテラル `\n`** が渡り、SFT 学習時の実際の改行（LF）と一致しません。PowerShell では必ずバッククォートの **`` `n ``** を使用してください（Bash では `$'\n'`）。
> 2. **末尾スペース**: 学習テンプレートは `"user: <質問>\nassistant: "`（`assistant:` の後ろに**半角スペース 1 文字**）です。
> 3. **推論モード・戦略・シード**: `--fast-f32`（`float32`）とデフォルト（`float64`）、および `--strategy greedy` と `--strategy top_p --top-p 0.9 --temperature 0.7 --seed 42` で出力が変わります。

### Windows PowerShell（リポジトリルート `d:\ws\projects\Nerune` から実行）

```powershell
# 1. 元の「織田信長モデル」(.zip) — 名言「織田信長に移住しました。」の完全再現
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py chat `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip --fast-f32 `
  --prompt "user: 織田信長について教えてください。`nassistant: " `
  --strategy top_p --top-p 0.9 --temperature 0.7 --seed 42 --max-new-tokens 64

# 2. リンク済み別バンドル (5 フレーズリンク済み) — 織田信長の修正応答を完全再現
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py chat `
  artifacts\models\Nerune-89M-JA-v0.1.0-linked --fast-f32 `
  --prompt "user: 織田信長について教えてください。`nassistant: " `
  --strategy greedy --max-new-tokens 48

# 3. リンク済みフレーズ一覧と空き予約レーン確認（102 レーン空き）
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py list-skills `
  artifacts\models\Nerune-89M-JA-v0.1.0-linked

# 4. 新しい多トークンフレーズを追加リンク（元の zip は触らず linked 派生を拡張）
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py link-phrase `
  artifacts\models\Nerune-89M-JA-v0.1.0-linked `
  --symbol skill::custom_greeting `
  --trigger-prompt "user: 合言葉は？`nassistant: " `
  --reply-text "ネルネとセルネです。" `
  --out-bundle artifacts\models\Nerune-89M-JA-v0.1.0-linked-v2

# 5. 対話モード（自動テンプレート整形・ストリーミング出力）
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py chat `
  artifacts\models\Nerune-89M-JA-v0.1.0-linked --fast-f32 --stream `
  --strategy greedy --max-new-tokens 64
```

### Bash / macOS / Linux

```bash
python experiments/model_semantic_ir/nerune_bundle_cli.py chat \
  artifacts/models/Nerune-89M-JA-v0.1.0.zip --fast-f32 \
  --prompt $'user: 織田信長について教えてください。\nassistant: ' \
  --strategy top_p --top-p 0.9 --temperature 0.7 --seed 42 --max-new-tokens 64
```
