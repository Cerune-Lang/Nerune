# Verified-iWSP 実 LLM 連携 CEGIS 実測：連続領域差分検証 vs 疎な有限格子フィードバック（98 試行 A/B 監査：`4B / 7B / 14B`）

日本語 | [English](verified-iwsp-real-llm-cegis.en.md)

[ドキュメント案内](../README.md) | [双方向コンパイラ検証技術記事](model-semantic-ir-bidirectional-verification.ja.md) | [研究範囲・実測・反例](../research-overview.ja.md) | [Colab T4 実行ノートブック](../../colab/nerune_verified_iwsp_colab.ipynb) | [双方向コンパイラ README](../../experiments/bidirectional_compiler/README.md) | [Python 実験 README](../../experiments/model_semantic_ir/README.md)

---

## 要旨（Executive Summary）

[iWSP（Mehta et al., 2026, arXiv:2611.18114）](../../REFERENCES.md)が提案した重み空間プログラミングの反復ループを、LLM 監査依存や有限点テストから **連続領域差分検証（SISM 付き `DifferentialZonotope` + Branch-and-Bound）駆動の CEGIS ループ（Verified-iWSP）** へ引き上げた場合の挙動を、ローカル GPU 上の実 LLM（`gemma3:4b` / `qwen2.5-coder:7b`, RTX 3070 8 GB）および Google Colab Pro T4（16 GB）上の **`qwen2.5-coder:14b`**（いずれも OpenAI 互換 `/v1/chat/completions`）で実測した。

正解定数をプロンプトから一切伏せた 7 タスク（深層 / 入れ子 ReLU 修復・合成・`CE22` 内点バンプ罠・有界 `while t < 4` Looped Transformer 修復・`F2` 非有界ループ拒否）に対し、4 段階の比較実験（**Run 1: 単一反例** → **Run 2: 多様反例バンドル `witness_bundle`** → **Run 3: `witness_bundle` + 代数推論 CoT** → **Run 4: Colab T4 `qwen2.5-coder:14b` コードのみ**）を計 **98 完了試行**（＋`llama3.2:latest` タイムアウト 2 記録・Colab T4 `7B` CoT 途中中断 6 記録をそのまま保全）実施した。

主な実測結果は次の通りである。

- **誤受理（`CE22` False Pass）の完全除去**：疎な有限格子フィードバック（`finite_grid_scalar`, `grid_n = 3`）は受理 10 件中 **7 件が誤受理（70.0%、すべて `T5` の内点バンプ誤差 `0.5` を `grid_err = 0.0` で通過）** したのに対し、Nerune 連続領域 CEGIS（`cegis_continuous` / `cegis_multi_witness`）は受理 6 件中 **誤受理 0 件（0.0%）** で、全受理プログラムが `max_diff_ub = 0.0` かつ Cerune 全 4 経路バイト一致を達成した。
- **検証器オーバーヘッドは 0.5% 未満（Linux Colab `14B` 単体で `0.028%`）**：Rust CLI [`nerune-neir verified-iwsp`](../../experiments/bidirectional_compiler/src/bin/nerune_neir.rs)（厳密ループ展開 `unroll_relu_to_deep_mlp` + SISM `DifferentialZonotope` + BnB）の合計実行時間は、全 49 本の CEGIS 試行全体で **6.548 秒**（LLM 推論合計 **1,455.07 秒** に対し **`0.450%`**）。Colab T4 Linux 上の `qwen2.5-coder:14b` では **0.094 秒 / 333.12 秒（`0.028%`、LLM 比 3,544 倍高速）** だった。
- **`F2` 非有界ループ自己修復率 100%**：`T7` の `while h > 0.0` に対し、`4B / 7B / 14B` の全 3 モデルが全条件（CEGIS `7/7`・Grid `7/7`）で有界 `while t < 4` へ修復した。
- **`7B → 14B` スケーリング効果（CoT なし同一条件比較）**：`qwen2.5-coder:14b`（Run 4）は構文エラーを **`6 → 0`**（14 試行すべて構文エラーゼロ）へ完全解消し、CoT なしで **`T1`（1 ターン）＋`T4`（3 ターン）の 2/7（28.6%）** を通過した（同一条件の `7B` Run 2 は `T1` のみ `1/7`、`finite_grid_scalar` の `14B` は **`0/7` かつ誤受理率 `100.0%`**）。
- **確認された限界（誠実な報告）**：外部の数値・記号ソルバを持たないテキスト推論単体では、`14B` まで拡大しても 4〜5 パラメータ同時推定（`T2`, `T3`）や 4 ステップ再帰冪乗（`1.25^4`, `0.75^4` を含む `T6`, `T7`）を 6 ターン以内で完全解まで収束させることはできなかった。また `T5` でも `14B` は `0.0` への単純化ではなく **10 項交互ハットの打消し級数（141 パラメータ）** へ固執した。

---

## 1. 実験基盤と接続プロトコル（ローカル Ollama vs `nerune_openai_server.py`）

```mermaid
flowchart LR
  LLM["Local LLM Server\n(Ollama /v1/chat/completions\nsame contract as nerune_openai_server.py)"] <-->|"JSON messages / Cerune code"| RUN["run_verified_iwsp_real_llm.py\n(stdlib urllib, 0 extra deps)"]
  RUN -->|"spec.ceru + cand.ceru\n[lo, hi], eps=1e-3, grid_n=3"| CLI["nerune-neir verified-iwsp\n(Rust Release)"]
  CLI -->|"mode=looped"| UNROLL["unroll_relu_to_deep_mlp\n(T86 skip-pair exact)"]
  CLI -->|"mode=deep"| DEEP["compile_multi_output_hir_to_deep_mlp"]
  UNROLL --> DZ["DifferentialZonotope\n(SISM + Branch-and-Bound)"]
  DEEP --> DZ
  DZ -->|"accepted / FailureCategory /\nmax_diff_ub / witness_bundle"| RUN
  CLI -.->|"parallel sparse grid audit\n(CE22 measurement)"| GRID["grid_n=3 check"]
```

### 実行環境とバックエンドの透明性

- **GPU / ホスト**: `NVIDIA GeForce RTX 3070`（`8192 MiB` VRAM、実験時空き `5901–6699 MiB`）。
- **実 LLM サーバ**: ローカル Python 環境（`experiments/model_semantic_ir/.venv`）には `torch` / `transformers` が未導入かつクラウド API キーも未設定のため、稼働中のローカル **Ollama OpenAI 互換 `/v1/chat/completions`**（`http://127.0.0.1:11434/v1`）へ直接接続して実測した。
- **[`nerune_openai_server.py`](../../experiments/model_semantic_ir/nerune_openai_server.py) との互換性**: ランナー [`run_verified_iwsp_real_llm.py`](../../experiments/model_semantic_ir/run_verified_iwsp_real_llm.py) は標準の OpenAI `/v1/chat/completions` JSON（`model`, `messages`, `temperature`, `max_tokens`, `stream: false`）のみを使用し、`--base-url http://127.0.0.1:8769/v1 --model nerune-qwen-coder-7b-patched` へそのまま差し替え可能である（プロトコル整合は [`test_verified_iwsp_real_llm.py`](../../experiments/model_semantic_ir/test_verified_iwsp_real_llm.py) で自動テスト済み）。ただし本記事の実測数値は Ollama 上の量子化モデルに対するものであり、`nerune_openai_server.py` 経由のオーバーレイ付き 7B 実機での再測ではない点を明記する。
- **モデル選択と除外しなかった障害記録**: `/v1/models` に表示されたうち、`qwen3.5:4b` および `qwen2.5:7b-instruct` は Ollama サーバから HTTP 404（`"model ... not found"`）を返した。`qwen2.5-coder:7b`（4.7 GB）と `gemma3:4b`（3.3 GB）は全 84 試行で API エラー 0 件で完走した。`llama3.2:latest`（2.0 GB）は `gemma3:4b` からのモデル切替後に `TimeoutError` となり、Run 1 JSON 内に 2 件の `api_error` 記録をそのまま保存している。

---

## 2. タスク設計（正解数値の非リーク）

全 7 タスクで、目標関数の正解定数をプロンプト本文に含めず、`eps = 1e-3`・`max_boxes = 256`・`max_depth = 4`・`grid_n = 3`・`max_turns = 6`・`temperature = 0.0` で実行した。

| Task ID | トラック / モード | 定義域 | 隠し目標仕様（プロンプト非開示） | 初期状態・狙い |
| --- | --- | --- | --- | --- |
| `T1_clamp_repair` | A / `deep` | `[-1.5, 1.5]` | `relu(x0 + 0.5) - relu(x0 - 0.5) - 0.5` | 3 定数ずれ（`0.2, 0.8, 0.3`）の修復 |
| `T2_hinge_bias_scale_repair` | A / `deep` | `[-1.5, 1.5]` | `0.75 + 1.5*relu(x0 - 0.25) - 2.0*relu(-x0 - 0.5)` | 5 定数ずれ（バイアス・傾き・折点）の修復 |
| `T3_2d_nested_relu_repair` | A / `deep` | `[-1.0, 1.0]^2` | `relu(x0 + x1 - 0.2) - 0.5*relu(relu(x0 - 0.3) - 0.4)` | 2D 深さ 2 入れ子 ReLU の修復 |
| `T4_deadzone_synth` | A / `deep` | `[-1.2, 1.2]` | `relu(x0 - 0.4) + relu(-x0 - 0.4)` | 初期コードなし（`theta` 合成） |
| `T5_interior_bump_ce22_trap` | A / `deep` | `[-1.0, 1.0]` | `0.0` | `CE22` 罠 `relu(0.5 - |x0 - 0.5|)`（3 点格子 `{-1, 0, 1}` で誤差 `0.0`、内点 `0.5` で誤差 `0.5`） |
| `T6_looped_damped_iter_repair` | B / `looped` | `[-1.0, 1.0]` | `h=0.5*x0-0.2; while t<4 { h+=0.25*relu(x0-h); }` | 入力注入付き 4 ステップ共有ループの修復 |
| `T7_looped_f2_and_alpha_repair` | B / `looped` | `[-1.0, 1.0]` | `h=0.5*x0+0.4; while t<4 { h+=0.25*relu(h); }` | **非有界 `while h > 0.0`（`F2` 拒否）** + `b0, alpha` 修復 |

**比較アーム（同一初期コード・同一検証器）**:
- `cegis_continuous`（Run 1）/ `cegis_multi_witness`（Run 2, 3）：`FailureCategory`・`diff_status`・`max_diff_ub`・具体反例 `CounterexampleWitness`（Run 2/3 では最大 8 点の多様反例 `witness_bundle`）を返却。
- `finite_grid_scalar`：iWSP 型の疎な有限格子（`grid_n = 3`）スカラー最大誤差と PASS/FAIL のみ返却。`finite_grid_passed = true` で即座に停止し、事後に Nerune SISM で真の連続検証を行い `false_pass` を厳密計測する。

---

## 3. 全 4 段階・98 完了試行の実測結果

凍結生ログ:
- Run 1（単一反例・コードのみ・ローカル RTX 3070）: [`observations_verified_iwsp_real_llm_v1_single_witness.json`](../../experiments/model_semantic_ir/observations_verified_iwsp_real_llm_v1_single_witness.json)（30 レコード＝28 完了＋`llama3.2:latest` 2 タイムアウト）
- Run 2（`witness_bundle`・コードのみ + `relu` 構文例・ローカル RTX 3070）: [`observations_verified_iwsp_real_llm_v2_multi_witness.json`](../../experiments/model_semantic_ir/observations_verified_iwsp_real_llm_v2_multi_witness.json)（28 完了）
- Run 3（`witness_bundle` + 代数推論 CoT・ローカル RTX 3070）: [`observations_verified_iwsp_real_llm_v3_cot.json`](../../experiments/model_semantic_ir/observations_verified_iwsp_real_llm_v3_cot.json)（28 完了）
- Run 4（Colab Pro T4 16 GB・`qwen2.5-coder:14b` コードのみ・14 完了、2026-12-19T03:21:48Z）: Colab 出力 `/content/nerune_verified_iwsp_out/observations_verified_iwsp_colab_14b_v2.json`（326 KB, `sha256:506d81a45eb0a3141a3f49ead744323e4697b07a45788ed21203ab1ccf867903`）。※ ブラウザ webview ダウンロードがローカルパスを返さなかったため、本リポジトリには SHA-256 とターミナル出力から検証済みメトリクス・コード抜粋のみを記録し、生 JSON は Colab ランタイム側に保持している（途中中断した `7B` CoT 6 記録 `observations_verified_iwsp_colab_7b_cot_partial.json`, `sha256:5bf2146cfee6afa83d421c4eed45d8392ffb96d1939ba700ebef44ee8cd16759` も同様：`T1` タイムアウト 1 件＋`T2`–`T6` 未解決、`955.75 s` LLM vs `0.102 s` 検証器）。

### 3.1 モデル × 条件別の詳細テーブル

| Run | Feedback Mode | Model | 健全受理 | 誤受理 (`false_pass`) | 誤受理率（受理中） | 平均呼出（受理時） | `F2` 修復 | 構文エラー計 | LLM 合計 (s) | 検証器合計 (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Run 1** | `cegis_continuous` | `qwen2.5-coder:7b` | 1/7 (`T1`) | **0** | **0.0%** (0/1) | 3.0 | 1/1 | 6 | 70.49 | 0.959 |
| **Run 1** | `finite_grid_scalar` | `qwen2.5-coder:7b` | 1/7 (`T1`) | **1** (`T5`) | 50.0% (1/2) | 3.0 | 1/1 | 6 | 47.55 | 0.797 |
| **Run 1** | `cegis_continuous` | `gemma3:4b` | 0/7 | **0** | 0.0% (0/0) | — | 1/1 | 6 | 73.87 | 1.689 |
| **Run 1** | `finite_grid_scalar` | `gemma3:4b` | 1/7 (`T1`) | **1** (`T5`) | 50.0% (1/2) | 3.0 | 1/1 | 6 | 57.43 | 0.775 |
| **Run 2** | `cegis_multi_witness` | `qwen2.5-coder:7b` | 1/7 (`T1`) | **0** | **0.0%** (0/1) | **1.0** | 1/1 | 6 | 63.17 | 0.772 |
| **Run 2** | `finite_grid_scalar` | `qwen2.5-coder:7b` | 1/7 (`T1`) | **1** (`T5`) | 50.0% (1/2) | 3.0 | 1/1 | 6 | 45.98 | 0.726 |
| **Run 2** | `cegis_multi_witness` | `gemma3:4b` | 0/7 | **0** | 0.0% (0/0) | — | 1/1 | 7 | 85.47 | 1.020 |
| **Run 2** | `finite_grid_scalar` | `gemma3:4b` | 0/7 | **1** (`T5`) | 100.0% (1/1) | — | 1/1 | 6 | 58.89 | 0.866 |
| **Run 3** | `cegis_multi_witness` | `qwen2.5-coder:7b` | **1/7 (`T4`)** | **0** | **0.0%** (0/1) | 3.0 | 1/1 | 8 | 576.39 | 0.894 |
| **Run 3** | `finite_grid_scalar` | `qwen2.5-coder:7b` | 0/7 | **1** (`T5`) | 100.0% (1/1) | — | 1/1 | 3 | 469.05 | 0.891 |
| **Run 3** | `cegis_multi_witness` | `gemma3:4b` | **1/7 (`T1`)** | **0** | **0.0%** (0/1) | 5.0 | 1/1 | 18 | 252.56 | 1.120 |
| **Run 3** | `finite_grid_scalar` | `gemma3:4b` | 0/7 | **1** (`T5`) | 100.0% (1/1) | — | 1/1 | 17 | 234.93 | 0.942 |
| **Run 4 (Colab T4)** | `cegis_multi_witness` | **`qwen2.5-coder:14b`** | **2/7 (`T1, T4`)** | **0** | **0.0%** (0/2) | **2.0** | 1/1 | **0** | 333.12 | **0.094** |
| **Run 4 (Colab T4)** | `finite_grid_scalar` | `qwen2.5-coder:14b` | 0/7 | **1** (`T5`) | 100.0% (1/1) | — | 1/1 | **0** | 278.43 | 0.107 |

### 3.2 全 98 完了試行の集計比較（`gemma3:4b` + `qwen2.5-coder:7b` + `qwen2.5-coder:14b`）

| 集計指標 | Nerune 連続領域 CEGIS | 疎な有限格子 (`grid_n = 3`) |
| --- | ---: | ---: |
| 完了試行数 | 49 | 49 |
| アーム受理数 / うち真の連続等価 (`verified_pass`) | 6 / **6** | 10 / 3 |
| 誤受理（`false_pass`） / 誤受理率 | **0 / 0.0%** | **7 / 70.0%** |
| `F2` 非有界ループ自己修復率 | **7/7 (100%)** | **7/7 (100%)** |
| LLM 推論合計時間 | 1,455.07 s | 1,192.26 s |
| Rust 検証器合計時間（LLM 比） | **6.548 s (`0.450%`)** | 5.104 s (`0.428%`) |

### 3.3 Colab T4 `qwen2.5-coder:14b`（Run 4）の詳細知見

- **構文忠実度の完全改善**: `4B / 7B` で頻発した Cerune 型注釈・`return` 漏れ（`6〜18` 件）が **`0 / 14 試行`（ゼロ）** へ解消された。
- **CoT なしでの `T4` 合成成功**: 同一のコードのみ・`witness_bundle` 条件で、`7B`（Run 2）が `T1` のみ（`1/7`）だったのに対し、`14B` は **`T1`（1 ターン、`params=7`）と `T4`（3 ターン、`let theta: f64 = 0.4;`, `params=7`）** の `2/7` を `max_diff_ub = 0.0` で通過した。一方、`14B` の `finite_grid_scalar` は `T1`（`ub=1.917`）・`T4`（`ub=1.466`）とも未解決かつ `T5` を誤受理（`0/7` 健全受理・誤受理率 `100%`）した。
- **Cerune 全 4 経路一致確認**: Colab `14B` が生成した `T1` と `T4` のプログラムはいずれも `run` / `run-mir` / `run-mir --ssa` / `run-vm` の全 4 経路でバイト一致した（`T1: -0.5\n0.25\n0.5`, `T4: 0.79999999999999993\n0\n0.19999999999999996`）。
- **`14B` 固有の限界観測**:
  - `T5`（`CE22` 内点バンプ）で `0.0` へ単純化せず、10 項交互ハットの打消し級数（**`params = 141`**, `ub = 3.969`）へ膨張させた。
  - `T6` では `(b0, alpha)` を `(0.1, 0.5) → (-0.002, 0.06)` へ単調縮小し、`T7` では `F2`（`while t < 4`）修復後に同一 `(0.1, 0.5)` を 6 ターン繰り返した（`temperature = 0.0` のコードのみ固定点）。
- **Colab T4 での CoT コスト**: 途中中断した `7B` CoT（6 試行）はコンテキストが `3887/4096` に達し `955.75 s`（約 16 分）を要したため、[Colab ノートブック](../../colab/nerune_verified_iwsp_colab.ipynb) のデフォルトを `ALLOW_COT = False`・`TIMEOUT_SEC = 300`・`OLLAMA_MODELS = ["qwen2.5-coder:14b"]` へ最適化した。

---

## 4. 生トランスクリプトから確認できた実挙動ハイライト

1. **多点反例による 1 ターン収束（Run 2, `qwen2.5-coder:7b`, `T1_clamp_repair`）**
   Run 1（単一反例）では `0.2/0.8/0.3 → 0.3/0.7/0.4 → 0.4/0.6/0.5 → 0.5/0.5/0.5` の 3 ターンを要したが、Run 2 で `witness_bundle` を渡すと **Turn 1（1 呼出、`max_diff_ub = 0.0`, `boxes = 1`）** で完全収束した。
2. **CoT + `witness_bundle` による合成成功（Run 3, `qwen2.5-coder:7b`, `T4_deadzone_synth`）**
   Turn 1 `theta = 0.5`（`x = ±1.2: spec=0.8, cand=0.7`）→ Turn 2 `theta = 0.3`（`cand=0.9`）→ Turn 3 **`theta = 0.4`（`max_diff_ub = 0.0`）**。一方 `finite_grid_scalar + CoT` では 6 ターン消費しても `max_diff_ub = 1.466` で未解決だった。同様に Run 3 の `gemma3:4b` も `T1` を 5 ターンで完全証明受理した。
3. **実 LLM 生成・証明済みプログラムの Cerune 全 4 経路バイト一致**
   - `qwen2.5-coder:7b` 生成 `T1`（Run 2）および `gemma3:4b` 生成 `T1`（Run 3）: `run` / `run-mir` / `run-mir --ssa` / `run-vm` すべて `-0.5\n0.25\n0.5` で一致。
   - `qwen2.5-coder:7b` 生成 `T4`（Run 3）: 全 4 経路 `0.79999999999999993\n0\n0.19999999999999996` で一致。
4. **`CE22` トラップと 3 種類の実失敗モード**
   - **Run 1（`T5`）**: 連続検証が `x = 0.5`（誤差 `0.5`）を即座に突きつけた際、`qwen2.5-coder:7b` は `relu(...) * (1.0 - relu(...))` 等の非線形積を繰り返し付け足し、Nerune の 7 分類診断 `IrRepresentationLimit` で 6 回連続拒否された。
   - **Run 2（`T5`）**: 同じ罠に対し `qwen2.5-coder:7b` はバンプ係数を毎ターン半減（`0.5 → 0.25 → 0.125 → 0.0625 → 0.03125 → 0.015625 → 0.0078125`、**64 分の 1**）したが 6 ターンでは `eps = 1e-3` に届かず。
   - **Run 1（`T4`）・Run 2（`T4`）**: Cerune が Rust 風暗黙リターンや型なし `let theta = 0.5;` を許さないため構文エラーが連続した（Run 3 で明示型注釈ルールを追加後に解消）。
   - **Run 1（`T7`）vs Run 3（`T7`）**: Run 1 では単一反例が毎回 `x = [0.0]` に張り付いたため `b0` の 1 次元二分探索（`0.1 → 0.2 → 0.15 → 0.175 → 0.1625 → 0.1875`）で停滞した。Run 3（`witness_bundle` + CoT）では **`while t < 4` と `b0 = 0.4` の両方を完全復元** し（`alpha` は `0.1` で `0.25` に未達、`ub = 3.409`）、明確な前進を示した。
   - **CoT の副作用（誠実なトレードオフ）**: `allow_cot = true` は LLM 推論時間を `4〜9×` 増やし、`gemma3:4b` の構文エラー（`6–7 → 17–18`）および `qwen2.5-coder:7b` `T5` の `max_tokens = 1536` 途中切れ（`expected Equal, found Eof`）を招いた。

---

## 5. 次の技術的課題と再現コマンド

本実測により、「**検証器側（0.6% 未満のオーバーヘッド・誤受理ゼロ・多様反例供給）はすでに実エージェント投入水準**である一方、**4B–7B LLM のテキスト暗算のみが多パラメータ再帰方程式のボトルネック**である」という明確な設計示唆が得られた。次の自然な拡張は、CEGIS ループ内に検証済み数値／線形計画ソルバツールを接続する **Tool-Augmented Verified-iWSP** および `nerune_openai_server.py` 経由のオーバーレイ付き 7B 実機検証である。

```powershell
# 1. Rust verified-iwsp テスト & リリースビルド（unroll_relu_to_deep_mlp + SISM + CE22 CLI）
cargo test --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --test looped_transformer_tests
cargo build --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir

# 2. オフライン単体・CLI 結合・凍結 3 JSON スキーマ検証（ライブ Ollama 不要）
experiments/model_semantic_ir/.venv/Scripts/python.exe -m unittest -v experiments/model_semantic_ir/test_verified_iwsp_real_llm.py

# 3. ライブ OpenAI 互換サーバ（Ollama または nerune_openai_server.py）での再現実行例
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_verified_iwsp_real_llm.py `
  --base-url http://127.0.0.1:11434/v1 `
  --models qwen2.5-coder:7b,gemma3:4b `
  --modes cegis_multi_witness,finite_grid_scalar `
  --allow-cot --max-turns 6 --temperature 0.0 --max-tokens 1536 `
  --out observations_verified_iwsp_repro.json
```
