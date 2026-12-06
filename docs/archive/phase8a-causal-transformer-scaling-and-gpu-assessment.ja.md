# Phase 8a: 学習済み Causal Transformer 検証・スケーリング実測・GPU 導入判断レポート

## 1. 目的と検証対象
本レポートは、Phase 1〜7c で整備した Nerune の検証・編集基盤（NEIR v2 `tensor_graph`・Cerune 4 経路・Rust/Python 独立実行器・Lean 4 形式検証）を **実際に学習させた Causal Transformer 言語モデル** へ統合適用し、同時に計算時間・メモリ使用量を実測して [Cerune GPU Compute Target 設計](../specs/cerune-gpu-compute-target-design.ja.md) の着手要否を定量的に判定した記録である。

- 観測データ（モデル検証）: [`experiments/model_semantic_ir/observations_phase8a.json`](../../experiments/model_semantic_ir/observations_phase8a.json)
- 観測データ（スケーリング実測）: [`experiments/model_semantic_ir/observations_phase8a_perf.json`](../../experiments/model_semantic_ir/observations_phase8a_perf.json)
- 形式証明（Lean 4）: [`experiments/formal_verification/NeruneVerify/CausalLMContract.lean`](../../experiments/formal_verification/NeruneVerify/CausalLMContract.lean)

---

## 2. 学習済み Causal Transformer 統合検証の結果
対象モデル：1-layer Pre-Norm Causal Multi-Head Transformer LM（`vocab=8, seq_len=8, d_model=16, n_heads=2, d_ff=32`, `f64` 決定論的 Adam 120 ステップ学習、所要時間 `348.9 ms`）。

| 検証項目 | 結果 | 区分 |
|---|---|---|
| 文脈依存次トークン予測の学習 | 損失 `2.109 → 0.238`、文脈位置正解率 `5.58% → 100.0%` | 実験成功 |
| **RQ8a-1a**: 学習後 MHA ゲージ不変性（$S_H \ltimes \prod_h (GL \times GL)$） | 最大 logit 誤差 `2.04e-14` | 実験成功（T15/T16/T18 対応） |
| **RQ8a-1b**: 学習後 Causal Prefix 遮断・KV-Cache 等価性 | 未来リーク `0.0`（ビット厳密）、KV-Cache 誤差 `1.42e-14` | 実験成功（T19 対応） |
| **RQ8a-2**: 学習後 FFN 予約デッドレーン編集（T8 マージン認証、最終 LN なし） | 不変領域 $I$（85 token）リーク `0.0`、編集領域 $E$（43 token）誤差 `5.33e-15` | 実験成功（T32 対応） |
| **CE10**: 最終段 LayerNorm 付き LM ヘッドの非ターゲット語彙リーク | $E$ 上で非ターゲット語彙へ `0.0534` のリークを確認 | **反例（構造的限界）**（Lean CE10 証明済） |
| **RQ8a-3**: 3 言語パリティ（Cerune 4 経路 == Rust NEIR == Python） | `seq_len=4, d_model=8, d_ff=16, vocab=8` で `<= 1e-12` 一致 | 実験成功 |

---

## 3. 計算時間・メモリ・FLOPs のスケーリング実測

### 3.1 Python (NumPy CPU `f64`) スケーリング実測（1 Block Forward）

| `(T, d_model)` | `d_ff` | NumPy 中央値 (ms) | 総 FLOPs | Attention FLOP 比率 | NEIR 静的メモリ見積り (Bytes) |
|---:|---:|---:|---:|---:|---:|
| `(4, 8)` | 16 | `0.103` | `4,608` | `11.1%` | `7,296` |
| `(8, 16)` | 32 | `0.216` | `36,864` | `11.1%` | `29,696` |
| `(16, 32)` | 64 | `0.361` | `294,912` | `11.1%` | `118,784` |
| `(32, 64)` | 128 | `0.683` | `2,359,296` | `11.1%` | `475,136` |
| `(64, 64)` | 128 | `1.682` | `5,242,880` | `20.0%` | `720,896` |
| `(64, 128)` | 256 | `2.391` | `18,874,368` | `11.1%` | `1,900,544` |
| `(128, 128)` | 256 | `4.006` | `41,943,040` | `20.0%` | `2,883,584` |
| `(256, 128)` | 256 | `7.922` | `100,663,296` | **`33.3%`** | `5,242,880` |

### 3.2 バックエンド間の比較（`T=4, d_model=8, d_ff=16, vocab=8`）
- **Python (NumPy CPU `f64`)**: `0.103 ms`
- **Cerune 4 経路（`examples/causal_transformer_lm.ceru`, 2 forward passes + parse/check）**:
  - `run-vm`: `92.8 ms`
  - `run` (AST/IR): `108.1 ms`
  - `run-mir`: `193.2 ms`
  - `run-mir --ssa`: `492.2 ms`

---

## 4. GPU 導入要否の定量的判定（Go / No-Go）

**現時点の判定：GPU 実装はまだ不要（No-Go）。優先すべきは CPU 実行系のオーバーヘッド解消。**

1. **計算本体は CPU で十分高速**：`T=256, d=128`（約 1 億 FLOPs, メモリ `5.24 MB`）でも CPU `f64` 単スレッド／BLAS で **`7.92 ms`** に収まっており、現在の研究・検証スケール（小〜中規模モデルでの回路抽出・編集・形式検証）では CPU がボトルネックになっていない。
2. **真のボトルネックは Cerune のインタプリタ／VM ループオーバーヘッド**：`T=4, d=8` の小規模モデルで NumPy `0.10 ms` に対し Cerune VM が `92.8 ms`（約 900 倍）を要しており、ここで GPU を導入してもホスト起動・転送・インタプリタ律速のため効果が出ない。
3. **GPU 着手の定量的トリガー基準**：
   - **第 1 優先**：Cerune 本体側での CPU ネイティブコード生成（LLVM/Cranelift 等）または決定的 `f64` カーネル呼び出しにより、Cerune と Rust/NumPy のギャップを 1〜2 桁以上縮める。
   - **GPU 着手条件（Go 基準）**：`T >= 512, d >= 512` 以上（Attention FLOP 比率 `> 50%`、CPU 1 forward `> 100 ms` または学習 1 epoch `> 10 min`）を Nerune の実研究ターゲットに含める段階で、[Cerune GPU Compute Target 設計](../specs/cerune-gpu-compute-target-design.ja.md)（決定的並列リダクション・暗黙の `f32` 降格禁止）に着手する。

---

## 5. 追記：Phase 8b 多層スケーリング実測と中間層編集の限界（CE11）
2 層・4 層 Causal Transformer（[`observations_phase8b_perf.json`](../../experiments/model_semantic_ir/observations_phase8b_perf.json)）での追加実測結果：

| `(L, T, d_model)` | NumPy 中央値 (ms) | 総 FLOPs | NEIR 静的メモリ見積り (Bytes) |
|---:|---:|---:|---:|
| `(1, 16, 32)` | `0.381` | `294,912` | `118,784` |
| `(2, 16, 32)` | `0.728` | `589,824` | `237,568` |
| `(4, 16, 32)` | `1.546` | `1,179,648` | `475,136` |
| `(2, 64, 64)` | `3.076` | `10,485,760` | `1,441,792` |
| `(4, 64, 64)` | `6.272` | `20,971,520` | `2,883,584` |
| `(4, 128, 128)` | `17.296` | `167,772,160` | `11,534,336` |

- 層数 $L$ に対して時間・メモリとも厳密に線形スケールし、4 層 `T=128, d=128`（約 1.68 億 FLOPs, `11.53 MB`）でも CPU `f64` で **`17.30 ms`**。GPU 導入判定（No-Go・CPU 実行系最適化優先）は多層化後も変わらない。
- 2 層誘導タスク（Associative Recall, 正解率 `100.0%`）の編集検証では、最終層（`L1`）の予約デッドレーン編集は不変領域 $I$ リーク `0.0` を維持した一方、中間層（`L0`）への位置 $t_0$ 局所編集は **過去 ($t < t_0$) には `0.0` で遮断されるが、未来 ($t > t_0$) へは `L1` の Causal Attention 経由で非ゼロ波及（`7.104`）** することを観測・Lean 4 証明した（**CE11**, [`MultiLayerCausal.lean`](../../experiments/formal_verification/NeruneVerify/MultiLayerCausal.lean)）。

