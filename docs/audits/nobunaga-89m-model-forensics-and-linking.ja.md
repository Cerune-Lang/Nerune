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
  --reply-text "ネルネとセルーンです。" `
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

---

## 5. 実戦強化：宣言的マニフェスト・マルチプロトタイプ共有トランク・Layer 6 → Layer 11 多層直列パイプライン（定理 T69 実証）

単層単発の `link-phrase` を発展させ、[nerune_bundle_cli.py](../../experiments/model_semantic_ir/nerune_bundle_cli.py) に次の 4 サブコマンドを追加し、別派生バンドル `artifacts/models/Nerune-89M-JA-v0.1.0-pipeline`（`.gitignore` 管理）で 89M 織田信長モデルに対する実証を行った。

- `link-manifest`: 宣言的 JSON マニフェスト（`nerune-skill-manifest-v1`、[examples/skills/nobunaga_89m_manifest.json](../../examples/skills/nobunaga_89m_manifest.json)）から、複数言い換え（マルチプロトタイプ）フレーズと多層直列パイプラインを一括リンクし、固定 64 アラインプール確保・全トリガ再検証・未知言い換えテスト・クロス検出器隔離・コントロール `0.0e+00` 検証を自動実行する。
- `link-pipeline` / `unlink-pipeline`: Lean 4 定理 **T69（`serial_pipeline_layer_composition_sound`）** の実 Transformer 実装。
  1. **Quiet Residual Bus（低干渉直交バス基底）**: Unembedding 行列 $W_{\mathrm{lm}} \in \mathbb{R}^{768 \times 8192}$ のグラム行列 $G = W_{\mathrm{lm}} W_{\mathrm{lm}}^\top$ の最小固有ベクトル（$\lambda_0 = 0.604, \lambda_1 = 0.682, \lambda_2 = 0.701$ vs 最大 $263.4$）を直交バスチャネル $e_0, e_1, e_2$ として自動確保する。語彙ロジットへの直接擾乱が極めて小さく（$\alpha = 100$ 注入時でも $\max|\text{logits}| \approx 11.35$）、Layer 7〜10 を通過してもチャネル間の直交性（`cos(Nob+b0, Cap+b1) = -0.022`）を保つ。
  2. **Stage 1（Layer 6 意図分類器・2 レーン ReLU 飽和クランプ）**: 各言い換えプロトタイプごとに 2 本の dead lane で $\mathrm{ReLU}(\cos - \tau_{\mathrm{low}}) - \mathrm{ReLU}(\cos - \tau_{\mathrm{high}})$ のレール・トゥ・レール飽和クランプを構成し、$\cos \le \tau_{\mathrm{low}}$ で厳密 `0.0`、$\cos \ge \tau_{\mathrm{high}}$ で一定振幅 $100 \cdot e_k$ を残差ストリームへ送出する。
  3. **Stage 2（Layer 11 回答生成器・単一コンシューマ収束＋共有トランク圧縮）**: Layer 6 が送出したバス信号により、言い回しが全く異なる 3 種の質問すべてが Layer 11 `ln2` で **単一コンシューマレーン 1 本（最小コサイン `0.9955〜0.9986`）** へ収束する。Step 1 以降は共有トランク自動マージによりレーン数を 60% 以上削減する。
- `verify-skills`: ディスクから再読込し、SHA-256・全トリガ・未知言い換え・全パイプラインの **T69 因果アブレーション（Layer 6 をゼロ化すると Layer 11 コンシューマの活性化が厳密 `0.0` になる証明）**・元バンドル比較を一括検証する。

### 5.1 層別セマンティック分離マージンの実測（Layer 6〜11）

初期実行時（$\tau_{\mathrm{low}} = 0.90$）に、自動クロス検出器ガードが Layer 6 上の文末テンプレート重複（「自己紹介してください。」vs「光合成について教えてください。」の `cos = 0.9194`）をフェイルクローズで検出し、保存前に安全停止した。全トリガ・未知言い換え 8 種・コントロール 6 種（「徳川家康について教えてください。」含む）の層別分離マージンを実測した結果は次の通りである：

| 層 | 異トピック最大 cos | コントロール最大 cos | 未知言い換え最小 cos | 分離マージン |
|---:|---:|---:|---:|---:|
| **Layer 6** | `0.9194` | `0.9199`（徳川家康 vs 織田信長） | `0.9374` | **`+0.0175`**（`tau=0.93` で完全分離） |
| **Layer 7** | `0.8818` | `0.8354` | `0.9090` | `+0.0272` |
| **Layer 8** | `0.7858` | `0.7878` | `0.8858` | **`+0.0980`**（Layer 6 の 5.6 倍） |
| **Layer 9** | `0.7110` | `0.7487` | `0.8808` | **`+0.1321`**（Layer 6 の 7.5 倍） |
| **Layer 11** | `0.7319` | `0.7524` | `0.9237` | `+0.1713` |

### 5.2 `nobunaga_89m_manifest.json` 一括リンク実測結果（`d_ff = 3328` 固定・残り 82 レーン空き）

| Symbol | 種別 | 構成 / バス固有値 | 使用レーン（単純展開比） | Step-0 収束最小 cos | **T69 因果アブレーション（L6 遮断時 L11 活性 / cos）** | 登録トリガ | 未知言い換え |
|---|---|---|---|---:|---:|---:|---:|
| `pipe::nobunaga_bio` | Pipeline (`L6→L11`) | Bus ch0 (`λ=0.604`) | L6: 6 / L11: **30**（81→49 マージ） | **`0.99796`**（1 レーン） | **`0.0`**（`0.9980 → 0.2215`） | **3/3 (`eos`)** | **2/2 (`eos`)** |
| `pipe::japan_capital` | Pipeline (`L6→L11`) | Bus ch1 (`λ=0.682`) | L6: 6 / L11: **27**（81→52 マージ） | **`0.99858`**（1 レーン） | **`0.0`**（`0.9986 → 0.0626`） | **3/3 (`eos`)** | **2/2 (`eos`)** |
| `pipe::nerune_identity` | Pipeline (`L6→L11`) | Bus ch2 (`λ=0.701`) | L6: 6 / L11: **33**（75→40 マージ） | **`0.99553`**（1 レーン） | **`0.0`**（`0.9955 → 0.1962`） | **3/3 (`eos`)** | **1/2 (`eos`)**（2 件目も全文一致・末尾 `<EOS>` のみ未達） |
| `fact::photosynthesis` | Multi-Proto (`L11`) | 3 言い換え共有トランク | L11: **50**（138→88 マージ） | — | — | **3/3 (`eos`)** | **1/1 (`eos`)** |
| `skill::cerune_intro` | Multi-Proto (`L11`) | 3 言い換え共有トランク | L11: **35**（90→55 マージ） | — | — | **3/3 (`eos`)** | **1/1 (`eos`)** |

- **登録トリガ全 15/15 完全一致（`<EOS>` 停止）**、**未知言い換え 7/8 完全一致（`<EOS>` 停止）**（8 件目 `自己紹介をお願いします。` も 24 トークン本文を完全生成）。
- **クロス検出器発火**: **`0.0`（完全ゼロ）**。
- **全 6 コントロールプロンプト**（挨拶・東京の人口・プログラミング・富士山・**徳川家康**・**大阪の名物**）:
  - 固定プール基準比: **`0.0e+00`（全 6 種ビット完全一致）**
  - 元 `.zip` (`d_ff=3072`) 比: 最大 `6.68e-06`（`float32` OpenBLAS `3072→3328` タイル分割の丸め差のみで発火ゼロ）

### 5.3 宣言的マニフェスト＆多層パイプラインの厳密再現コマンド（Windows PowerShell）

```powershell
# 1. 元 .zip から宣言的マニフェストで一括リンク（元の .zip は無改変）
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py link-manifest `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip `
  --manifest examples\skills\nobunaga_89m_manifest.json `
  --out-bundle artifacts\models\Nerune-89M-JA-v0.1.0-pipeline

# 2. 保存済みパイプラインバンドルの全自動検証（SHA-256・15トリガ・8未知言い換え・T69因果アブレーション・元zip比較）
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py verify-skills `
  artifacts\models\Nerune-89M-JA-v0.1.0-pipeline `
  --manifest examples\skills\nobunaga_89m_manifest.json `
  --base-bundle artifacts\models\Nerune-89M-JA-v0.1.0.zip

# 3. 未知の言い換えで Layer 6 -> Quiet Bus -> Layer 11 パイプライン推論を確認
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py chat `
  artifacts\models\Nerune-89M-JA-v0.1.0-pipeline --fast-f32 `
  --prompt "user: 織田信長って誰？`nassistant: " `
  --strategy greedy --max-new-tokens 48

# 4. 近縁ドメインのコントロール質問（「徳川家康」）が一切誤発火しないことを確認
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py chat `
  artifacts\models\Nerune-89M-JA-v0.1.0-pipeline --fast-f32 `
  --prompt "user: 徳川家康について教えてください。`nassistant: " `
  --strategy greedy --max-new-tokens 48
```

---

## 6. v2 改良：EOS 制御・層別可変 `d_ff`・T68 厳密認証・10 / 50 / 100 スキルスケーラビリティ検証

### 6.1 設計改善の 3 点と幾何学的検証

1. **EOS 制御の修正（`eos_threshold` 分離＋`no_merge_eos: true`）**:
   - v1 で未知言い換え `自己紹介をお願いします。` が本文 24 トークン生成後に末尾 `<EOS>` だけ取りこぼした原因は、`<EOS>` レーンが他プロトタイプへ共有トランクマージされていた点にあった。
   - 単純に `eos_threshold = 0.83` まで下げると他スキルの「〜です。」用 `<EOS>` が `pipe::japan_capital` の 1 文目末「日本の首都は東京です。」で早期発火する干渉も実測された。
   - **`no_merge_eos: true`（プロトタイプ別 `<EOS>` レーン温存）＋ `eos_threshold = 0.88`** により、本文途中・複数文の厳密さを一切損なわず **登録トリガ 15/15・未知言い換え 8/8（100% `<EOS>` 停止）** を両立した。
2. **層別可変 `d_ff`（Per-Layer Variable `d_ff`）**:
   - 従来は dead-lane プール拡張時に全 12 層を一律拡張していたが、[phase11d_tiny_chat.py](../../experiments/model_semantic_ir/phase11d_tiny_chat.py) と [nerune_bundle_cli.py](../../experiments/model_semantic_ir/nerune_bundle_cli.py) を `model_config.layer_d_ff` 対応（後方互換、`f64` KV-Cache パリティ `<= 1e-12` 維持）とし、**実際に使う検出層（Layer 9）と生成層（Layer 11）のみ**を 64 アライン拡張する構成へ刷新した。
   - v2 マニフェストでは `layer_d_ff = [3072×9, 3136, 3072, 3328]`（未使用 10 層は完全無拡張）となり、元 `.zip` との `float32` 丸め差も `6.68e-06 → 3.81e-06` へ半減した。
3. **Theorem T68 厳密認証（Layer 9 検出器＋Step-0 バスコンシューマ）**:
   - 単位球面上の部分テンプレート中心化（$\beta \in (0, 1]$）を実測したところ、ベース重み無改変のまま入力 $z$ を中心化できない制約により `min_para - tau_T68` の余裕はむしろ減少することが判明した。
   - 一方、検出器を **Layer 9**（異トピック最大 $\cos = 0.7110$）へ移し、`detector_threshold = 0.93`（$2\tau^2 - 1 = 0.7298 > 0.7110$）・`consumer_threshold = 0.75`（Quiet Bus 間 $\cos \approx -0.02 \sim +0.01$）とすることで、**`strict_t68_detector_and_bus: true`（フェイルクローズ）の下で v2 マニフェストの全パイプライン 3/3 が Detector・Step-0 Bus ともに T68 厳密認証を達成**した（`weights_sha256: sha256:40948e864b1b1c50d3e14c3e6c06b8c9edf7bd5f8582b3435545231dd72feccf`）。

### 6.2 10・50・100 スキルスケーラビリティ実測（89M 織田信長モデル）

[benchmark_nobunaga_scalability.py](../../experiments/model_semantic_ir/benchmark_nobunaga_scalability.py) を用いて、10 分野×10 問＝計 100 件の日本語事実 QA パイプライン（Layer 9 → Quiet Residual Bus `ch0..ch99` → Layer 11、`detector_threshold=0.96, consumer_threshold=0.78, chain_threshold=0.975, eos_threshold=0.96`）を 89M 織田信長モデルへ実リンクした結果（出力先 `artifacts/models/Nerune-89M-JA-v0.1.0-scale-{10,50,100}` は `.gitignore` 管理）：

| 指標 | **10 スキル** | **50 スキル** | **100 スキル** |
|---|---:|---:|---:|
| **バッチ後トリガ完全一致** | **10 / 10 (100%)** | **50 / 50 (100%)** | **100 / 100 (100%)** |
| **バッチ後 `<EOS>` 停止** | **10 / 10 (100%)** | **50 / 50 (100%)** | **100 / 100 (100%)** |
| **T69 因果アブレーション（L9 遮断→L11=`0.0`）** | **10 / 10 (100%)** | **50 / 50 (100%)** | **100 / 100 (100%)** |
| **T68 厳密認証：Step-0 バスコンシューマ** | **10 / 10 (100%)** | **50 / 50 (100%)** | **100 / 100 (100%)** |
| **T68 厳密認証：Layer 9 検出器 (`tau=0.96`)** | 7 / 10 (`70%`) | 36 / 50 (`72%`) | 76 / 100 (`76%`) |
| **T68 厳密認証：全チェーン** | 1 / 10 | 17 / 50 | 55 / 100 |
| **クロス検出器誤発火（$N(N-1)$ ペア）** | **`0` / 90 (`0.0`)** | **`0` / 2,450 (`0.0`)** | **`0` / 9,900 (`0.0`)** |
| **無関係コントロール 8 種漏洩（固定プール比）** | **`0.0e+00`** | **`0.0e+00`** | **`0.0e+00`** |
| **層別 `d_ff`（L0〜8, L10 は `3072` 固定）** | L9:`3136` / L11:`3200` | L9:`3200` / L11:`3712` | L9:`3328` / L11:`4288` |
| **パラメータ増分（層別可変 vs 全層一律比）** | **`+0.32%`**（`8.0×` 節約） | **`+1.28%`**（`10.0×` 節約） | **`+2.46%`**（vs `+24.36%`, **`9.91×` 節約**） |
| **保存サイズ（`model_weights.npz`, f32）** | `352.36 MB` | `355.74 MB` | **`359.87 MB`**（100 スキルで +8.5 MB） |
| **Quiet Bus 固有値 `[min .. max]`** | `[0.6035 .. 0.7419]` | `[0.6035 .. 0.8906]` | **`[0.6035 .. 1.0484]`**（最大 `263.4` の 1/250） |
| **Step-0 異バス間最大 cos** | `0.2404` | `0.2936` | **`0.2936`**（50→100 で飽和） |
| **CPU 推論速度（`tok/s`, Ctrl / Skill 中央値）** | `48.6` / `56.0` | `51.5` / `59.7` | **`45.0` / `57.8`**（元 `50.9`） |
| **リンク所要時間（CPU）** | `22.5 s` | `102.1 s` | **`221.0 s`**（約 `2.2 s/skill` の線形 $O(N)$） |

> [!NOTE]
> **100 スキルにおける T68 検出器認証率（76/100）の正直な解釈**: 100 問には「水素の元素記号は？」「酸素の元素記号は？」のような最小対（同一テンプレート 1 語違い）が含まれるため、Layer 9 の最大ペア間 $\cos$ が `0.9489` に達する。実測では `tau = 0.96 > 0.9489` のため **9,900 ペアすべてで誤発火 `0.0`** だが、球面最悪ケースの T68 十分条件 $2\tau^2 - 1 \ge 0.9489$ を厳密に満たすには $\tau \ge 0.987$ が必要となる。一方、Quiet Residual Bus を通過した **Step-0 コンシューマは 100/100 すべて T68 厳密認証**を自動達成した。

### 6.3 10・50・100 スキル検証の再現コマンド（Windows PowerShell）

```powershell
# 1. 10・50・100 スキル・スケーラビリティベンチマーク一括実行（元 .zip は無改変）
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\benchmark_nobunaga_scalability.py `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip `
  --counts 10 50 100 `
  --save-dir-prefix artifacts\models\Nerune-89M-JA-v0.1.0-scale

# 2. 100 スキルリンク済みモデル（Bus ch99・100 番目スキル）の応答確認
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py chat `
  artifacts\models\Nerune-89M-JA-v0.1.0-scale-100 --fast-f32 `
  --prompt "user: 白鳥の湖の作曲家は？`nassistant: " `
  --strategy greedy --max-new-tokens 32
```

---

## 7. 非リンク入力ストレス監査（Hard Negatives 30 問＋一般・2 ターン 20 問×48 トークン＋長文 Perplexity 423 位置）

Step 0 のロジット差のみでは検知できない「自由生成途中（Step 1〜47）の Layer 11 チェーン誤発火」および「1 語違い近縁質問（Hard Negative）による Layer 9 検出器誤発火」を全ステップ監視するため、[audit_unlinked_stress.py](../../experiments/model_semantic_ir/audit_unlinked_stress.py) を構築し、元モデル `.zip` と突き合わせて Before / After を検証した。

### 7.1 監査で見つかった 2 件の実用バグ（Before）と修正後の全項目ゼロ化（After）

| 対象バンドル・条件 | Hard Negatives 30 問（一致 / 発火） | 一般・2 ターン 20 問（一致 / 発火） | 長文 10 本 423 位置（発火 / PPL / NLL 差） | 備考 |
|---|---:|---:|---:|---|
| **`-pipeline` Before**（`chain=0.88`, `eos=0.88`） | 28/30（L9:0 / **L11:4**） | 20/20（L9:0 / **L11:1**） | **3 回** / `21.2968` (`3.19e-04`) | `Ruby`・`魔王` の Step 30 で L11 チェーンが本文改変（最大 cos `0.9311`） |
| **`-pipeline` After**（`chain=0.945`, `eos=0.95`） | **30/30（発火 `0`）** | **20/20（発火 `0`）** | **`0` 回 / `21.2899` (`3.38e-09`)** | 全ステップ誤発火ゼロ・Full T68 `2/3`（代償として未知言い換えは `8/8→4/8`） |
| **`-scale-100` Before**（`det=0.96`, `chain=0.975`） | 30/30（**L9:1 / L11:1**） | **20/20（発火 `0`）** | **`0` 回 / `21.2899` (`5.01e-09`)** | 「長野県」が「長崎県」の L9 検出器へ誤発火（`cos=0.9773`、偶然頭文字「長」一致） |
| **`-scale-100` After**（`det=0.985`, `gap=0.01`, `chain=0.975`） | **30/30（発火 `0`）** | **20/20（発火 `0`）** | **`0` 回 / `21.2899` (`5.01e-09`)** | **100/100 一致＋L9 T68 `99/100`＋Bus T68 `100/100`＋全ステップ誤発火 `0`** |

> [!IMPORTANT]
> **構造的な知見（パレート境界）**: `-pipeline` の Before / After により、Step 0 でのみ Quiet Bus を注入する単発バス方式では「Layer 11 の途中チェーン（Step 1〜K）がステートレスであるため、`chain_threshold` を緩めると未知言い換えは増えるが一般文中の頻出表現（プログラミング・二酸化炭素・〜として知られ）で誤発火し、引き締めると誤発火ゼロになるが未知言い換えが `8/8 → 4/8` へ減る」という明確なパレート境界が実証された。このパレート境界自体を突破するには、Step 1〜K でもバス信号を保持・再注入する **Persistent Bus Latching** が次のアーキテクチャ課題となる。

### 7.2 非リンク入力ストレス監査の再現コマンド（Windows PowerShell）

```powershell
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\audit_unlinked_stress.py `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip `
  artifacts\models\Nerune-89M-JA-v0.1.0-pipeline `
  artifacts\models\Nerune-89M-JA-v0.1.0-scale-100 `
  --max-new-tokens 48
```

---

## 8. Neural ABI（NABI）& ANI — 織田信長 89M モデルの内部通信マップ（Communication Map）と空きレジスタ空間

Nerune ではニューラルネットワーク内部の結合規約を次の 2 層で整理する：
- **Neural ABI（NABI）**: 重み空間レベルの低水準規約（どの直交部分空間が既存回路の使用中レジスタか／どの部分空間を空きレジスタとして層間引数・状態フラグ輸送に割り当てるか／衝突禁止契約 T64〜T69）。
- **ANI（Application Neural Interface）**: NABI の上に載る上位の宣言的スキル接続インターフェース（`nerune-skill-manifest-v1` / `.ciir` / `nerune_bundle_cli.py`）。

Elhage et al. (2021)、Merullo et al. (2024, *Talking Heads*)、Wang (2026, *The Communication Map of a Transformer*) に基づき、[nabi_comm_map.py](../../experiments/model_semantic_ir/nabi_comm_map.py)（CLI: `nerune_bundle_cli.py comm-map`）を用いて、未改変の 89M 織田信長モデル（`Nerune-89M-JA-v0.1.0.zip`）の重み幾何だけから内部通信マップと空きレジスタ空間を抽出し、因果アブレーションで検証した。

### 8.1 全 9,504 組ヘッド対の結合マップと Talking-Heads 低ランク通信チャネル

- **ランダム帰無分布比 $3\sigma$ 超の有向ヘッド対**: `Q` **86.8%**、`K` **87.6%**、`V` **49.5%**、Q/K/V いずれか **91.1%**（帰無期待値 `0.03608`、実測 $3\sigma$ = `0.03721`）。
- **極端な低ランク通信チャネル（Effective Rank 1.27〜1.60）**:
  - `L3H6 → L4H4` (`K`): 結合係数 **`0.18827`（ランダム比 `5.22×`）**、第 1 特異値エネルギー **`96.8%`**、実効ランク **`1.28`**
  - `L3H6 → L4H8` (`K`): 結合係数 **`0.18136`（`5.03×`）**、第 1 特異値 **`96.8%`**、実効ランク **`1.28`**
  - `L3H6 → L4H3` (`K`): 結合係数 **`0.17918`（`4.97×`）**、第 1 特異値 **`96.9%`**、実効ランク **`1.27`**
  - `L2H6 / L2H9 → L3H6` (`Q`): 結合係数 **`0.121`（`3.36×`）**、第 1 特異値 **`93.9%`**、実効ランク **`1.55`**
- **RW-PCA エネルギー集中**: 768 次元のうち **上位わずか 8 次元で全 Q/K/V 結合エネルギーの `80.61%`、全 K 結合の `87.01%`** が集中している。

### 8.2 因果部分空間アブレーション：使用中 ABI vs ランダム vs NABI 空きレジスタ

残差ストリームから各手法の上位 $k \in \{2, 4, 8, 16\}$ 次元だけを射影除去し、反復系列の in-context copying（Induction）精度と日本語長文 10 本（423 位置）の Perplexity を実測した：

| 除去した部分空間（全 `768` 次元中） | Induction コピー精度（基準 `15.97%`） | 日本語 Perplexity（基準 `21.29`） |
|---|---:|---:|
| **創発 ABI 使用中レジスタ（RW-PCA, 2 次元）** | **`6.94%`（-56.5% 崩壊）** | **`27.44`（+28.9% 悪化）** |
| **創発 ABI 使用中レジスタ（RW-PCA, 8 次元）** | **`5.56%`（-65.2% 崩壊）** | **`30.91`（+45.2% 悪化）** |
| **創発 ABI 使用中レジスタ（RW-PCA, 16 次元）** | `13.89%` | **`36.42`（+71.0% 悪化）** |
| ランダム直交部分空間（8 次元） | `17.36%` | `21.47`（+0.85%） |
| **NABI 空きレジスタ（2 / 4 / 8 / 16 次元すべて）** | **`15.97%`（全次元で 0.00% 劣化なし）** | **`21.03〜21.23`（劣化ゼロ）** |

### 8.3 真の NABI 空きレジスタ（$W_Q, W_K, W_V, W_1, W_{\mathrm{lm}}$ 統合最小固有空間）の輸送性能

Layer 7〜11 の全読込行列（Attention $W_Q, W_K, W_V$＋FFN $W_1$＋Unembedding $W_{\mathrm{lm}}$）を統合した読込グラム行列 $G_{\mathrm{NABI}}$ を固有分解すると、**768 次元中 581 チャネル（75.7%）**が等方基準（`0.001302`）未満の空きレジスタ空間に収まり、最大／最小読込エネルギー比は **`98.8×`** に達する。Layer 6 → Layer 11 輸送（$\alpha = 100$）を比較すると、真の NABI 空きレジスタは旧 $W_{\mathrm{lm}}$ のみ Quiet Bus を全指標で上回った：

| 輸送バス基底（Layer 6 → Layer 11, $\alpha=100$） | 異チャネル直交性（`\|cos\|` ↓） | バス方向生存率 `L6→L11`（`cos` ↑） | 語彙ロジット擾乱（`max\|logits\|` ↓） |
|---|---:|---:|---:|
| 使用中レジスタ（最悪比較対照） | `0.19574` | **`0.05348`**（L7〜10 で 95% 破壊） | `19.69` |
| 旧 $W_{\mathrm{lm}}$ のみ Quiet Bus | `0.05102` | `0.95402` | `12.61` |
| **真の NABI 空きレジスタ（$QKV+FFN+W_{\mathrm{lm}}$）** | **`0.02163`（2.4× 低干渉）** | **`0.96088`（最高忠実度）** | **`10.38`（最小擾乱）** |

### 8.4 Communication Map の再現コマンド（Windows PowerShell）

```powershell
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py comm-map `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip --src-layer 6
```

---

## 9. NABI Persistent Bus Latching（BOS-Sink 持続バス保持ヘッド）によるパレート境界の突破

第 7 章で見つかった「単発 Step-0 バスでは、未知言い換え汎化と自由生成中の途中誤発火ゼロがトレードオフになる」パレート境界を突破するため、**標準 Causal Softmax Attention のみ・ベース重み無改変**で動作する **BOS-Sink Persistent Bus Latch Head** を [nerune_bundle_cli.py](../../experiments/model_semantic_ir/nerune_bundle_cli.py) に実装し、89M 織田信長モデル（`artifacts/models/Nerune-89M-JA-v0.1.0-latched`、`.gitignore` 管理）で実証した。

### 9.1 3 段 NABI 持続ラッチ回路の仕組み

1. **Stage 1（Layer 9 検出器・急峻飽和クランプ）**: T68 厳密認証された Layer 9 検出器（`tau_low=0.93, gap=0.008`）が、対象質問または未知言い換えの `pos_prompt` において真の NABI 空きレジスタ空間（`u_bos` 直交）へ `100.0 * (e_beacon + e_k)` を送出する。
2. **Stage 2（Layer 10・追加 1 ヘッド `H12` = `layer_n_heads: [12×10, 13, 12]`, パラメータ増 +0.21%）**:
   - 位置 0（`<BOS>`）の Layer 10 `ln1[0]` が全プロンプトで不変（`max_diff = 0.000e+00`）であることを利用し、`W_V` を `u_bos` に完全直交させて `V[0] = 0.0` とする。
   - **非リンク入力**: `<BOS>` にスコア `+0.458`（非リンク最大 `+0.22`）で softmax weight **`1.0000000`** が吸着し、出力が **`0.0`（`float32` 1 ULP 未満）** になる。
   - **リンク入力（全デコードステップ `0..K`）**: `pos_prompt` の `e_beacon`（スコア `+0.70`）が `<BOS>` を上回り、Step 0〜K の全トークンが `pos_prompt` へ weight **`1.0000000`** で吸着し、`latch_ratio = 1.05`（50/50 電力比）の持続信号 `+40.75 * e_k` を残差ストリームへ自動配信する。
3. **Stage 3（Layer 11 生成器）**: 全ステップが `e_k` を伴うため、非リンク文との最大コサインは $1/\sqrt{1+r^2} \approx 0.69$ 以下へ強制分離される一方、未知言い換えは $(c+r^2)/(1+r^2) \approx 0.95+$ へ引き上げられる。

### 9.2 単発バス（v2）vs 持続ラッチ（v3）の比較（89M 実測・全ステップ監査）

| 構成（5 スキル・15 登録トリガ・8 未知言い換え） | 登録トリガ | 未知言い換え | Hard Negatives 30 問（一致 / 発火） | 一般・2 ターン 20 問（一致 / 発火） | 長文 423 位置（発火 / PPL / NLL 差） | T68 認証（Det / Bus） | L11 使用レーン |
|---|---:|---:|---:|---:|---:|---:|---:|
| v2 単発バス（緩め `chain=0.88`） | 15/15 | **8/8** | 28/30（**4 発火**） | 20/20（**1 発火**） | **3 回** / `21.2968` (`3.19e-4`) | 3/3 / 3/3 | 185 |
| v2 単発バス（厳格 `chain=0.945`） | 15/15 | 4/8（低下） | **30/30（`0`）** | **20/20（`0`）** | **`0` 回** / `21.2899` (`3.38e-9`) | 3/3 / 3/3 | 337 |
| **v3 NABI 持続ラッチ（`L9→L10 H12→L11`）** | **15/15** | **7/8（L9 通過分 7/7=100%）** | **30/30（`0` 発火）** | **20/20（`0` 発火）** | **`0` 回 / `21.2900` (`8.08e-7`)** | **5/5 / 5/5（100%）** | **176（48% 削減）** |

> [!NOTE]
> 8 件目の未知言い換え（`あなたは何者ですか？`）は Layer 9 検出器での cos が `0.9046 < 0.93` で未通過だったため、Layer 10 ラッチヘッドが `<BOS>` へ安全吸着し Layer 11 活性は厳密 `0.0`（`cos = 0.1241`）となった。Layer 9 を通過した 7/7 件はすべて `<EOS>` まで 100% 完全生成された。

### 9.3 持続ラッチ版の再現コマンド（Windows PowerShell）

```powershell
# 1. 元 .zip から v3 持続ラッチモデルを一括ビルド（元 .zip 無改変）
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py link-manifest `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip `
  --manifest examples\skills\nobunaga_89m_manifest.json `
  --out-bundle artifacts\models\Nerune-89M-JA-v0.1.0-latched

# 2. 全ステップ非リンク入力ストレス監査（30 Hard Negatives + 20 一般 + 423 長文位置すべて誤発火 0）
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\audit_unlinked_stress.py `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip `
  artifacts\models\Nerune-89M-JA-v0.1.0-latched `
  --max-new-tokens 48

# 3. 未知言い換え「日本の首都はどこ？」（2 文回答＋<EOS>）を確認
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py chat `
  artifacts\models\Nerune-89M-JA-v0.1.0-latched --fast-f32 `
  --prompt "user: 日本の首都はどこ？`nassistant: " `
  --strategy greedy --max-new-tokens 48
```

---

## 10. Multi-Turn Unlatch（4 段 NABI SR-Latch 回路）と Lean 4 形式証明（T70・T71）

第 9 章の 1 段持続ラッチ（v3）では、Turn 1 で発火した `e_beacon` が KV-Cache に残り続けるため、Turn 2 で無関係な質問（`user: こんにちは！\nassistant: `）を送ると Turn 1 のスキルが再乗っ取り（ハイジャック）される課題があった。これを **標準 Causal Softmax Attention＋FFN Dead Lane のみ（ベース重み無改変）** で解決する **4 段 NABI SR-Latch 回路** を [nerune_bundle_cli.py](../../experiments/model_semantic_ir/nerune_bundle_cli.py)（`_install_nabi_sr_latch_pair`, `unlatch_on_turn: true`）および [nobunaga_89m_srlatch_manifest.json](../../examples/skills/nobunaga_89m_srlatch_manifest.json) に実装し、89M 織田信長モデル（`artifacts/models/Nerune-89M-JA-v0.1.0-srlatch`）で実証した。

### 10.1 4 段 NABI SR-Latch アーキテクチャ（`L8 → L9 Watch+Reset → L10 SR-Latch → L11`）

1. **Stage 1（Layer 8 T68 SET 検出器）**: 登録トリガまたは未知言い換えの `pos_p1`（Turn 1 の `assistant: `）で、真の NABI 空きレジスタ空間へ `100.0 * (e_set + e_k)` を送出する（`T68` 5/5 認証、交差発火 `0.0`）。
2. **Stage 2（Layer 9 Watch Head `H12` + 2-Lane Turn-Reset Gate `lanes [3072, 3073]`）**:
   - `H_watch`（BOS-Sink ヘッド）が Turn 1 の `e_set` を検知し、Turn 1 以降の全位置へ `e_active`（`active_ratio = 1.05`）を配信する。非リンク会話では `<BOS>` に吸着して出力 `0.0`。
   - Layer 9 FFN の 2 レーン飽和ゲートが **「`e_active` が立っている かつ Turn 2 以降の `\nuser:` 境界」** のみで発火し（`reset_threshold = 0.875, gap = 0.015`）、`+140.0 * e_reset` を書き込む。非リンク会話では Cauchy-Schwarz 上界 $1/\sqrt{1+1.05^2} \approx 0.690 < 0.875$ により理論上も実測上も誤発火ゼロ。
3. **Stage 3（Layer 10 SR-Latch Head `H12`・優先順位 `s_reset > s_set > s_bos > s_noise`）**:
   - `W_K` が `1.50 * e_reset + 1.00 * e_set + 0.47 * u_bos` を持ち、`W_V` は `V[0] = 0`（BOS シンク）かつ `V[e_reset] = 0`（Reset シンク）、`V[e_k] = e_k`（スキルペイロード）に直交配置される。
   - **非リンク会話**: `<BOS>` に吸着 → 出力 `0.0`。
   - **Turn 1 応答中**: `e_set` に吸着 → 持続ペイロード `+40.25 * e_k` を全ステップ配信。
   - **Turn 2 以降（`\nuser:` 出現後）**: `1.50 * e_reset` が `1.00 * e_set` を厳密に上書きして `pos_u2` に吸着 → `V[u2] = 0` によりラッチ出力が **`0.0` に完全解除（Unlatch）** される。
4. **Stage 4（Layer 11 生成器）**: `layer_d_ff: [3072×8, 3136, 3136, 3072, 3328]`、`layer_n_heads: [12×9, 13, 13, 12]`、`allocated_lanes: L8=30, L9=2, L11=180`。

### 10.2 マルチターン解除の 89M 実測（Base vs v3 `-latched` vs v4 `-srlatch`）

| マルチターン検証ケース | v3 `-latched`（解除なし・L11 誤発火数） | **v4 `-srlatch`（4 段 SR-Latch・L9 Reset 位置 / L11 誤発火数）** | v4 出力の特徴 |
|---|---:|---:|---|
| `Turn1: 日本の首都はどこ？` → `Turn2: こんにちは！` | 乗っ取り発生（**24 回**） | L9 Reset `pos=56` / **`0` 回** | **`日本の首都は東京です。`（元 `.zip` とトークン 100% 完全一致）** |
| `Turn1: 織田信長って誰？` → `Turn2: 東京の人口は？` | 干渉発生（**15 回**） | L9 Reset `pos=54` / **`0` 回** | Turn 2 でスキル連鎖完全停止 |
| `Turn1: 光合成とは？` → `Turn2: 富士山の標高は？` → `Turn3: こんにちは！` | 2 ターン後も乗っ取り（**44 回**） | L9 Reset `pos=71, 114` / **`0` 回** | 3 ターン目でも L11 誤発火ゼロ |
| `Turn1: 日本の首都はどこ？` → `Turn2: Ceruneとは？` | Turn 1 が乗っ取り（**12 回**） | L9 Reset `pos=56` / **`0` 回** | Turn 1 の乗っ取りを完全遮断（下記注記） |

> [!NOTE]
> **単一ヘッド優先順位 SR-Latch の設計境界**: `s_reset > s_set` の単一ヘッド構成では、Turn 1 を確実に解除して Turn 2 以降を素モデルへ安全復帰させる一方、Turn 2 で*別の*リンクスキルを再発火させたい場合は `pos_u2`（Reset）が `pos_p2`（Turn 2 SET）よりも高スコアを維持するため未ラッチとなる。Turn 2 での別スキル再ラッチ（Recency-Aware SR-Latch）には位置バイアスまたは 2 ヘッド構成が次段の拡張課題となる。

### 10.3 全指標まとめ（単発性能＋全ステップ非リンクストレス監査）

- **単発性能**: 登録トリガ **`15/15`（100%＋`<EOS>`）**、未知言い換え **`6/8`（L8 通過分 100%）**、T68 認証 **`5/5` Det・`5/5` Step-0 Bus**、T69 因果アブレーション **`0.0`**、交差発火 **`0.0`**、制御入力差 vs プール **`0.0`**。
- **全ステップ非リンクストレス監査（`audit_unlinked_stress.py`, L9 Reset レーン含む）**:
  - **Hard Negatives 30 問**: **`30/30` トークン完全一致 / 誤発火 `0` 回**（`step0_max_abs_logit_diff = 7.63e-06`）
  - **一般・非リンク 2 ターン 20 問**: **`20/20` トークン完全一致 / 誤発火 `0` 回**（非リンク 2 ターンでの Reset 誤発火ゼロ）
  - **日本語長文 10 本（423 位置）**: **誤発火 `0` 回**、PPL `21.2899` → **`21.2898`**（`abs_nll_diff = 7.62e-06`）

### 10.4 Lean 4.36.0 形式証明の拡張（T70・T71、全 87/87 宣言 clean）

[NeuralLinker.lean](../../experiments/formal_verification/NeruneVerify/NeuralLinker.lean) に NABI 持続ラッチおよびマルチターン SR-Latch の全称定理 2 本を追加し、[AuditAxioms.lean](../../experiments/formal_verification/AuditAxioms.lean) / [run_audit.py](../../experiments/formal_verification/run_audit.py) で **75 普遍定理（T1〜T71）+ 12 反例 = 87/87 宣言 clean（`sorryAx` / 独自公理ゼロ）** を機械検証した：

- **T70（`bos_sink_latch_sound`）**: BOS-Sink ゼロ値アンカー（`V[0] = 0`）を持つ因果 Attention ヘッドについて、任意の `[LinearOrderedField F]`・系列長 $n+1$・次元 $d, m$ に対して、(1) `w[0] = 1` での厳密ゼロ出力、(2) `w[0] ≥ 1 - ε`・`|V| ≤ M` での出力摂動上界 $|out_r| \le (\varepsilon M)\|W_O[r]\|_1$、(3) `w[p] = 1` での厳密持続ブロードキャスト $V[p] W_O^T$ を全称証明。
- **T71（`sr_latch_turn_reset_sound`）**: 厳密優先順位 `sNoise < sBos < sSet < sReset` とゼロ値シンク（`V[0] = 0`, `V[u] = 0`）のもとで、(1) 非リンク会話（Idle）で `0` が一意最大・出力 `0`、(2) Turn 1（SET at `p`）で `p` が一意最大・出力 $V[p] W_O^T$、(3) Turn 2（RESET at `u`）で `u` が `p`・`0` を厳密支配し出力が厳密 `0` に復帰することを全称証明。

### 10.5 Multi-Turn SR-Latch・Lean 4 T70/T71 の再現コマンド（Windows PowerShell）

```powershell
# 1. 元 .zip から v4 Multi-Turn SR-Latch モデルを一括ビルド（元 .zip 無改変）
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py link-manifest `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip `
  --manifest examples\skills\nobunaga_89m_srlatch_manifest.json `
  --out-bundle artifacts\models\Nerune-89M-JA-v0.1.0-srlatch

# 2. マルチターン解除を確認（Turn 1 スキル発火後、Turn 2「こんにちは！」で元モデルへ復帰）
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py chat `
  artifacts\models\Nerune-89M-JA-v0.1.0-srlatch --fast-f32 `
  --prompt "user: 日本の首都はどこ？`nassistant: 日本の首都は東京です。政治・経済・文化の中心地として知られています。`nuser: こんにちは！`nassistant: " `
  --strategy greedy --max-new-tokens 48

# 3. 全ステップ非リンク入力ストレス監査（L9 Reset レーン含め誤発火 0）
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\audit_unlinked_stress.py `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip `
  artifacts\models\Nerune-89M-JA-v0.1.0-srlatch `
  --max-new-tokens 48

# 4. Lean 4.36.0 ビルド＋全 87 宣言（T1〜T71 + CE1〜CE12）公理監査
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\formal_verification\run_audit.py
```

---

## 11. Recency-Aware BOS-Clock SR-Latch（Turn 2/3 再ラッチ）と 100 スキル × SR-Latch スケーリング実証

第 10 章の設計境界（単一ヘッド `s_reset > s_set` では Turn 2 以降に別スキルを再ラッチできない）を突破する **5 段 Recency-Aware BOS-Clock SR-Latch**（スタック割当スクラッチレジスタ `PUSH / POP` 機構付き）と、**100 スキル × Multi-Turn SR-Latch（2 ヘッド自動シャーディング）** を [nerune_bundle_cli.py](../../experiments/model_semantic_ir/nerune_bundle_cli.py) および [benchmark_nobunaga_scalability.py](../../experiments/model_semantic_ir/benchmark_nobunaga_scalability.py) に実装し、89M 織田信長モデルと Lean 4.36.0（**定理 T72**）で検証した。

### 11.1 5 段 Recency-Aware BOS-Clock SR-Latch（`recency_clock: true`）の仕組み

[nobunaga_89m_recency_srlatch_manifest.json](../../examples/skills/nobunaga_89m_recency_srlatch_manifest.json) の 5 段回路（`layer_n_heads: [12×8, 13, 13, 13, 12]`、`layer_d_ff: [3072×6, 3136×4, 3072, 3392]`）：

1. **Stage 1（Layer 7 T68 SET + Layer 6 質問末尾 Turn-2 再トリガ検出器）**:
   - 89M 素モデルの内部解剖により、`assistant: ` 位置では Turn 1 の文脈が Layer 6〜9 に強く滲む一方、**Layer 6 の質問末尾トークン（`\nassistant:` 直前）**では未知の Turn 1 履歴を跨いだ同一質問コサインが `0.86〜0.93`、Hard Negatives 30 問（Turn 1/2 双方）の最大コサインが `0.8021` に分離されることを発見した。
   - Layer 7 登録トリガと Layer 6 質問末尾 Turn-2 検出器が同一の NABI バスチャネル `100.0 * (e_set + e_k)` を共有する。
2. **Stage 2（Layer 8: Watch Head `H12` + Reset Gate 2 レーン + NABI Stack PUSH 2 レーン）**:
   - `H_watch` が Turn 1 の `e_set` を検知し `e_active` を配信。Reset Gate が `(e_active + \nuser:)` で `141.421 * e_reset`（`100*(e_set + e_k)` とノルム完全一致）を書き込む。
   - 同時に `active_gate_lanes`（2 レーン）が **`e_active` 活性時のみ `+200.0 * e_clock_in` をスタック PUSH** する（非リンク入力では厳密 `0.0`）。
3. **Stage 3（Layer 9: Uniform Causal BOS-Clock `H12` + NABI Stack POP 2 レーン）**:
   - `W_Q = 0, W_K = 0` による純粋な一様因果平均 $w_{i,j} = 1/(i+1)$ で `e_clock_in + 0.7071*e_set + 0.50*e_reset`（イベント時ディップ防止補償）を積分し、任意の $p_1 \ge 1$ に対し狭義単調増加する時刻信号
     $$\text{clock}(i) \approx 1 - \frac{p_1}{i + 1}$$
     を `e_clock` へ書き出す。
   - 直後の Layer 9 FFN `clock_cancel_lanes`（2 レーン）が **`-200.0 * e_clock_in` をスタック POP** し、Layer 10・11 へ渡る前に一時レジスタ `e_clock_in` を `0.0` へ完全消去する。
4. **Stage 4（Layer 10: Recency-Aware SR-Latch `H12`）**:
   - `W_K = 0.48 * u_bos + 1.80 * e_set + 1.2728 * e_reset + 1.30 * e_clock` により、**最新イベント**（`SET` でも `RESET` でも）が一意に最大スコアを獲得する。
   - 89M 実機（`Turn1: 日本の首都 → Turn2: Ceruneとは？`）での実測生ロジット：**`<BOS>` (`224.32`) < 非イベント (`312.41`) < Turn 1 SET (`562.44`) < Turn 2 RESET (`647.19`) < Turn 2 再トリガ `Cerune` (`655.47`) → `softmax weight = 0.99975`!!**
5. **実機検証と設計境界**:
   - **単発性能**: 登録トリガ **`15/15`（100%＋`<EOS>`）**、Detector T68 **`5/5`**、T69 因果アブレーション **`0.0`**、交差発火 **`0.0`**、制御差 vs プール **`0.0`**。
   - **3 ターン連続検証**: `Turn 1: 日本の首都 → Turn 2: こんにちは！` および `Turn 1: 日本の首都 → Turn 2: Cerune → Turn 3: こんにちは！` でスキル誤発火 **`0` 回**。`Turn 1: 日本の首都 → Turn 2: 織田信長って誰？` では Layer 10 が `nobunaga_bio` へ再ラッチし、素モデルが `首都は東京です。` に固着する文脈から **`織田信長は戦国時代の武将で、天下統一の基礎を築きました。`** を Turn 2 で生成した（3 ターン目 `日本 → Cerune → 織田信長` でも Layer 6/8/9/10 が `nobunaga_bio` へ切替成功）。なお、単一ターン事前学習済みの 89M 素モデルでは Turn 1 の文脈滲みが強いため、Turn 2/3 の `<EOS>` 停止精度と一部スキル（`Cerune`）の Step-0 閾値は今後のマルチターン事前学習済みモデルまたは Turn-2 複数履歴キャリブレーションでさらに改善可能。
   - **全ステップ非リンクストレス監査（全 297 デッドレーン：`L6: 10, L7: 30, L8: 4, L9: 2, L11: 251`）**: Hard Negatives **`30/30` 誤発火 `0` 回**、一般・2 ターン **`20/20` トークン完全一致・誤発火 `0` 回**、日本語長文 **423 位置 誤発火 `0` 回**（PPL `21.2899 → 21.2862`, `abs_nll_diff = 1.74e-4`）。

### 11.2 100 スキル × Multi-Turn SR-Latch スケーリング実証（2 ヘッド自動シャーディング）

`d_head = 64` を超えるスキル数（$N = 100$）に対して、`_install_nabi_sr_latch_pair` が $\lceil N / d_{\text{head}} \rceil = 2$ 個の Latch ヘッド（`H12, H13`：同一 `W_Q, W_K` を共有し 100 本の直交 NABI 空きレジスタを分担）を自動シャーディング配置する実装を [benchmark_nobunaga_scalability.py](../../experiments/model_semantic_ir/benchmark_nobunaga_scalability.py)（`--sr-latch`）で 89M 実機計測した：

| 指標（89M・100 スキル） | 旧 100 スキル（単発バス・非ラッチ） | **新 100 スキル × Multi-Turn SR-Latch（2 ヘッド自動シャーディング）** |
|---|---:|---:|
| `layer_n_heads` / `layer_d_ff` | `[12×12]` / L9:3328, L11:4288 | **`[12×9, 13, 14, 12]`（+3 ヘッド）** / L8:3328, L9:3136, L11:4288 |
| 登録トリガ完全一致 / `<EOS>` 停止 | `100/100` / `100/100` | **`100/100` / `100/100`（100%）** |
| T68 認証（Det / Step-0 Bus / **Full Chain**） | `99/100` / `100/100` / `0/100` | **`99/100` / `100/100`（`max_cross=0.3935`） / `51/100`（大幅向上）** |
| T69 因果アブレーション / 交差発火 / 制御差 | `100/100` / `0/9,900` / `0.0` | **`100/100` / `0/9,900` / `0.0`** |
| パラメータ増 / メモリ節約倍率 / CPU 速度 | `+2.46%` / `9.91×` / `52.7 tok/s` | **`+3.20%` / `7.60×` / `46.8 tok/s`** |
| NABI 100 チャネル固有値範囲（$G_{\text{NABI}}$） | — | **`0.00058 〜 0.00069`（全 100 本が空きレジスタ空間内）** |
| マルチターン解除（第 1 シャード `#1`・第 2 シャード `#65, #100`） | 非対応 | **全シャードで L9 Reset 発火・Turn 2 L11 デコード誤発火 `0` 回** |
| 全ステップストレス監査（934 レーン：HN 30 / 一般 20 / 長文 423） | `0` / `0` / `0`（PPL `21.2899`） | **`30/30` 一致 `0` / `20/20` 一致 `0` / `423/423` `0`（PPL `21.2901`）** |

### 11.3 Lean 4.36.0 形式証明（定理 T72、全 88/88 宣言 clean）

[NeuralLinker.lean](../../experiments/formal_verification/NeruneVerify/NeuralLinker.lean) に **T72（`recency_clock_sr_latch_sound`）** と補題 `bos_clock_strictly_monotone` を追加し、[AuditAxioms.lean](../../experiments/formal_verification/AuditAxioms.lean) / [run_audit.py](../../experiments/formal_verification/run_audit.py) で **76 普遍定理（T1〜T72）+ 12 反例 = 88/88 宣言 clean（`sorryAx` / 独自公理ゼロ）** を機械検証した：
- 任意の順序体 `[LinearOrderedField F]`・任意の $p_1 > 0, 0 < a < b$ に対して $1 - p_1/a < 1 - p_1/b$ が普遍的に成立すること、および 5 フェーズ（`Idle(0) → Turn 1 Skill A → Turn 2 Reset(0) → Turn 2 Skill B 再ラッチ → Turn 3 Reset(0)`）の各段階で最新イベントが一意最大となり厳密な残差出力を与えることを全称証明した。

### 11.4 再現コマンド（Windows PowerShell）

```powershell
# 1. 5 段 Recency-Aware BOS-Clock SR-Latch バンドルをビルド
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py link-manifest `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip `
  --manifest examples\skills\nobunaga_89m_recency_srlatch_manifest.json `
  --out-bundle artifacts\models\Nerune-89M-JA-v0.1.0-recency

# 2. Turn 1「日本の首都」→ Turn 2「織田信長って誰？」の再ラッチ動作を確認
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\nerune_bundle_cli.py chat `
  artifacts\models\Nerune-89M-JA-v0.1.0-recency --fast-f32 `
  --prompt "user: 日本の首都はどこ？`nassistant: 日本の首都は東京です。政治・経済・文化の中心地として知られています。`nuser: 織田信長って誰？`nassistant: " `
  --strategy greedy --max-new-tokens 48

# 3. 100 スキル × Multi-Turn SR-Latch（2 ヘッド自動シャーディング）ベンチマーク＆ストレス監査
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\benchmark_nobunaga_scalability.py `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip --counts 100 --sr-latch `
  --detector-layer 8 --detector-threshold 0.985 --consumer-threshold 0.86 `
  --chain-threshold 0.955 --eos-threshold 0.962 `
  --save-dir-prefix artifacts\models\Nerune-89M-JA-v0.1.0-srlatch-scale

experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\model_semantic_ir\audit_unlinked_stress.py `
  artifacts\models\Nerune-89M-JA-v0.1.0.zip `
  artifacts\models\Nerune-89M-JA-v0.1.0-srlatch-scale-100 --max-new-tokens 48

# 4. Lean 4.36.0 ビルド＋全 88 宣言（T1〜T72 + CE1〜CE12）公理監査
experiments\model_semantic_ir\.venv\Scripts\python.exe experiments\formal_verification\run_audit.py
```
