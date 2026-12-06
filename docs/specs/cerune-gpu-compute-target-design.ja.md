# Cerune 汎用 Compute Target（GPU）設計メモ（長期本命アーキテクチャ）

[文書一覧へ戻る](../README.md) | [全体アーキテクチャ・責務分離](architecture-and-roadmap.ja.md) | [NEIR 仕様書](neir-specification.ja.md)

本書は、Nerune が将来的に **VAE / GAN / Diffusion / Transformer** を中〜実用規模へ拡張する際の本命アーキテクチャとして、**Cerune 本体へ ML 非依存の汎用 Compute Target（GPU）を追加するための事前設計**を定義します。

> [!IMPORTANT]
> **現段階では GPU 実装を急ぎません。** まずは CPU 上の決定的リファレンス（Cerune 4 経路・Quantelia・NEIR `tensor_graph`・Tensor 単位 AD）で意味論・静的形状・誤差契約・再現性を確立し、実測データに基づいて GPU 導入の Go/No-Go を判断します。

---

## 1. 責務分離：Cerune 本体に ML 構文を入れない

既存の 3 プロジェクト責務分離を維持します。

| プロジェクト | GPU 導入後の責務 | 含めないもの |
| --- | --- | --- |
| **Cerune** | 汎用プログラミング言語・既存 4 実行経路・`build native` に並ぶ **汎用データ並列 Compute Target**（例：`cerune build gpu`、SPIR-V / WGSL 生成、明示的バッファ予算、観測バンドル） | Attention / LayerNorm / Autograd / Optimizer 等の ML 専用構文 |
| **Quantelia** | ML 非依存の数値計算プリミティブ（`matmul`・転置・行リダクション・正規化・初等関数）の CPU リファレンスおよび Compute Target 向けカーネル実装 | ニューラルネットワーク層・学習ループ |
| **Nerune** | ML 層・Tensor AD・学習ループ・NEIR（`tensor_graph`）・形式検証・CPU オラクル対照テスト | GPU ドライバ固有のアドホックなバックエンド分岐 |

---

## 2. CPU 実測データと GPU 導入の判断基準（Go / No-Go）

### 2.1 現行 CPU 決定論リファレンスの実測値（2026-11-29）

今回整備した Tensor 基盤（[examples/tensor_foundation.ceru](../../examples/tensor_foundation.ceru)・[neir_io.py](../../experiments/model_semantic_ir/neir_io.py)・[neir_v2_tests.rs](../../experiments/bidirectional_compiler/tests/neir_v2_tests.rs)）での実測結果は以下の通りです。

| 計測対象 | 規模・内容 | 実行時間 | メモリ / グラフ規模 |
| --- | --- | ---: | --- |
| **Cerune 4 経路**（`tensor_foundation.ceru`） | 2×3 MatMul + LayerNorm + GELU + SumSq + 9×2 中心有限差分 + Attention + Box-Muller | IR: `236.9 ms` / MIR: `360.1 ms` / SSA: `657.4 ms` / VM: `177.9 ms`（4 経路バイト一致） | Tensor AD: **6 ノード / 34 float（272 B）**（スカラー Tape 比で約 20 倍削減） |
| **Python 独立実行器**（`neir_io.py`、`LayerNorm + Attention`） | $T=8, D=16$ | `0.37 ms` | 静的テンソル総量 `3.50 KB` |
| 同上 | $T=16, D=32$ | `2.21 ms` | `14.00 KB` |
| 同上 | $T=32, D=64$ | `17.14 ms` | `56.00 KB` |
| **Rust NEIR v2 テスト**（5 テスト計） | 多出力・深層 DAG・Smooth・`tensor_graph`・CLI | `260 ms`（全体） | `tensor_graph` 例: `288 B`（予算 `512 B` 以内） |

### 2.2 GPU 実装へ着手する判断基準

1. **トイ〜研究規模（$d \le 64, T \le 32$ のミニ VAE / GAN / Diffusion / Transformer）**：CPU 決定論リファレンス + Cerune `build native`（x86-64）で十分実用範囲。GPU は不要。
2. **GPU 着手トリガー**：
   - 単一学習ステップが CPU（`build native` / Rust リファレンス）で **1 秒を超え**、実験反復を明確に阻害する段階（目安：MNIST 28×28 以上の画像生成、または $d \ge 256, T \ge 128$ の多層 Transformer 学習）。
   - CPU リファレンス上で対象モデルの Tensor AD・NEIR `tensor_graph`・検証テストがすべて通っていること（オラクル不在での GPU 実装は禁止）。

---

## 3. 精度契約と「暗黙の精度低下」の禁止

GPU バックエンド間で IEEE-754 `f64` の対応状況が大きく異なります。

| ターゲット | `f64`（binary64）対応 | `f32`（binary32）対応 | 備考 |
| --- | --- | --- | --- |
| **Vulkan SPIR-V** | `shaderFloat64` 拡張（デスクトップ GPU 大半で対応、一部モバイル非対応） | 標準対応 | 厳密 `f64` 契約を維持しやすい第一候補 |
| **WebGPU / WGSL** | コア仕様では **非対応** | 標準対応 | 移植性は最高だが `f64` 契約を満たせない |
| **CUDA / PTX** | 対応（民生 GPU は `f64` スループットが 1/32〜1/64） | 高速 | ベンダーロックインが強い |

### 必須契約

1. **暗黙の `f64 -> f32` 低下を絶対禁止**：Cerune の `f64` カーネルを `f64` 非対応デバイス／ターゲット（例：素の WGSL）へコンパイルしようとした場合、**コンパイル時エラー（`UnsupportedPrecisionCapability`）として明示的に拒否**する。
2. **`f32` 利用の明示化**：`f32` を使う場合は、ソース・Quantelia（`tensor_f32.ceru`）・NEIR `semantics.precision = "ieee754_binary32"` すべてで型と精度を明示し、誤差階層（`ErrorTier`）と証明義務を `f64` 契約と混同しない。
3. **FMA（融合積和）の明示制御**：GPU が暗黙に `a * b + c` を `fma(a, b, c)` へ縮約すると CPU 非 FMA 経路と丸め結果が変わる。SPIR-V の `NoContraction` 装飾を既定とし、FMA 許可は明示フラグ化する。

---

## 4. 並列リダクション・演算順序・決定性契約

CPU リファレンス（Quantelia / NEIR）は **`bias_first_left_fold`** および **`left_to_right_k_fold`**（逐次左畳み込み）を採用しています。GPU でこれをそのまま並列化すると、以下の問題が生じます。

1. **非決定的リダクションの禁止**：
   - 浮動小数点に対する `atomicAdd` や、実行ごとにスレッド合流順が変わるリダクションは **仕様上禁止** とする（実行再現性と Cerune 観測契約を破壊するため）。
2. **固定木リダクション（Fixed-Tree Reduction）の導入**：
   - 行列積の内積や `LayerNorm` / `Softmax` の行和は、ワークグループサイズ（例：$W = 64$ または $256$）とタイル幅をカーネル仕様に固定した **`fixed_binary_tree_reduction`** とする。
   - 同一入力・同一カーネル・同一ターゲットでは **毎回ビット一致（run-to-run deterministic）** を保証する。
3. **CPU 逐次左畳み込みとの差分管理**：
   - `left_to_right_k_fold`（CPU）と `fixed_binary_tree_reduction`（GPU）は IEEE-754 の非結合性により微小差が生じる。
   - これを「暗黙に同じ」とみなさず、NEIR `semantics.accumulation_order` に `"fixed_binary_tree_reduction"` を別値として定義し、CPU オラクルとの最大誤差を観測バンドルに記録する。
   - 形式検証側では、将来の証明義務 **`OPEN-GPU-1`**（固定木リダクションの Higham 誤差上界 $\gamma_{\lceil \log_2 k \rceil}$ と Theorem T8 安全余裕 $\delta$ の接続）として明示的に管理する。

---

## 5. デバイスメモリと明示的リソース予算

Cerune 既存設計（`owned-arrays.ja.md` / `--array-heap-limit`）と同じ思想を GPU メモリへ拡張します。

1. **暗黙の Host ⇄ Device 転送を禁止**：
   - バッファ確保・Host→Device アップロード・Device→Host ダウンロードは明示的な操作として表現し、ループ内で意図しない転送が起きることを防ぐ。
2. **静的・実行時メモリ予算契約**：
   - NEIR `tensor_graph` の `memory_budget_bytes` および Cerune 側の `--gpu-buffer-limit <bytes>` により、確保上限を明示する。
   - 超過時は OOM クラッシュやドライバ依存の不定動作にせず、既存の `allocation-limit-exceeded` と同型の診断（`gpu-buffer-limit-exceeded`）で安全停止する。
3. **バッファ境界と所有権**：
   - 入力バッファ（read-only）と出力バッファ（write-only）のエイリアシングを静的検査で禁止し、データ競合を構造的に排除する。

---

## 6. 観測可能性・再現性（`cerune build gpu` 観測バンドル案）

既存の `cerune build native`（[Cerune `native-build.ja.md`](https://github.com/Cerune-Lang/Cerune/blob/master/docs/design/native-build.ja.md)）に倣い、新規ディレクトリ限定・非上書き・`manifest.json` 最後書込みで以下を記録します。

| 保存物 | 役割 |
| --- | --- |
| `manifest.json` | スキーマ版、Cerune 版、ターゲット（`spirv-vulkan-f64` 等）、精度契約、リダクション方式、メモリ予算、全成果物 SHA-256 |
| `kernel.ceir` / `kernel.mir.txt` | 元 Cerune 関数の HIR / MIR（CPU 4 経路と同一フロントエンド） |
| `kernel.spv` / `kernel.wgsl` | 生成されたコンピュートシェーダ本体と逆アセンブルテキスト |
| `dispatch_plan.json` | ワークグループサイズ、グリッド次元、バッファ束縛一覧、静的メモリ総量 |
| `device_audit.json`（実行時のみ） | 実行デバイス名、ドライバ版、`shaderFloat64` 有無、CPU 4 経路リファレンスとの最大絶対誤差・`ErrorTier` |

---

## 7. 段階的ロードマップ

1. **Phase G0（完了・現在地）**：Quantelia 数値プリミティブ + Nerune Tensor AD + NEIR `tensor_graph` 最小コア（静的形状・精度・乱数シード・メモリ予算契約）を CPU 決定論リファレンスとして確立し、Cerune 4 経路・Rust・Python で一致検証済み。
2. **Phase G1（次段・CPU 上でのモデル実証）**：この基盤上でミニ **VAE → GAN → Diffusion → Transformer** を順に構築し、学習時間・メモリ使用量のボトルネックを継続実測する。
3. **Phase G2（CPU ネイティブ高速化）**：Cerune `build native`（x86-64）と Rust 側 NEIR 実行器を高速 CPU 経路として活用し、Cerune 4 経路との一致検証を自動化。
4. **Phase G3（Cerune 汎用 Compute Target 試作）**：実測で GPU 着手トリガーを満たした段階で、Cerune 本体に最小の純粋データ並列カーネル出力（SPIR-V `shaderFloat64` + `NoContraction` + 固定木リダクション + 観測バンドル）を実装し、Quantelia の `matmul` から段階的に接続する。
