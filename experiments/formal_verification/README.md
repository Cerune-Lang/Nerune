# Nerune 形式検証パッケージ（`experiments/formal_verification`）

Nerune（ネルネ）の双方向コンパイラ・局所編集契約・区間演算（IBP）・滑らか活性化誤差上界・Transformer/VAE/GAN/Diffusion・因果抽象（DAS）・Tokenizer・**学習済みモデルへの静的リンクと状態保持回路**を対象とした、**独立した Lean 4 (`v4.36.0`) 形式検証パッケージ**です。

- **ゼロ外部依存・ゼロ `sorry`・ゼロ独自公理**: `mathlib4` や LibTorch を持ち込まず、Lean 4 カーネルのみで **27 モジュール・76 普遍定理 + 12 機械検証反例 = 88/88 宣言** を数秒で機械検証します。
- **Cerune / Quantelia との責務分離**: Cerune（セルーン）本体の Lean 検証基盤や Quantelia には手を入れず、Nerune の検証層として独立しています。
- **TorchLean とのツールチェーン整合**: [TorchLean](https://github.com/lean-dojo/TorchLean) と同一の `leanprover/lean4:v4.36.0` を採用しています。詳細調査と変換境界分析は [TorchLean 連携・形式検証設計メモ](../../docs/torchlean-formal-verification.ja.md) を参照してください。

---

## 1. 有限評価点テストと全称数学的証明の厳密な区別

| 検証区分 | 実行系 | 保証範囲 | 本リポジトリでの実体 |
| --- | --- | --- | --- |
| **全称数学的証明** (`universal_mathematical_proof`) | Lean 4.36.0 カーネル | 連続空間 $\forall x \in F^d$ または $\forall x \in [-R, R]^d$（非可算無限点）に対する構造的・代数的健全性 | 本パッケージ `NeruneVerify`（**76 普遍定理 + 12 機械検証反例 = 88/88 宣言**、`sorryAx` / 独自公理ゼロ） |
| **有限評価点差分テスト** (`finite_grid_differential_testing`) | Rust `cargo test` + Python `unittest` + Cerune 4 経路 | 具体的な学習済み・コンパイル済み重みに対する有限点・実機バンドル回帰検査（全空間の証明ではない） | Rust 50 統合テスト / Python 88 テスト / Cerune 16 例題 4 経路一致 |
| **未解決の証明義務** (`unproven_open_obligation`) | 未証明 | まだ機械証明されていない境界・超越関数・浮動小数点丸め誤差・4 経路等価性・多層 $L \ge 2$ 一般逆抽出（**証明済みとして扱わない**） | 未解決 6 項目（[Phase 11 要件・監査](../../docs/phase11-cerune-requirements-and-audit.ja.md) / `observations_formal_v0.json`） |

---

## 2. モジュール構成と検証済み領域（27 モジュール・88/88 宣言）

| 領域 | Lean 4 モジュール（`NeruneVerify/`） | 主な証明・反例の内容 |
| --- | --- | --- |
| **順序体・ベクトル基礎** | `OrderedField.lean`, `Vectors.lean` | `LinearOrderedField`、絶対値、`ReLU`、内積・$L_1$ ノルム・Holder 不等式 |
| **意味保存・区間演算・局所編集契約** | `SemanticPreservation.lean`, `DeadAndIBP.lean`, `EditContract.lean`, `SmoothBounds.lean`, `Counterexamples.lean` | HIR/IR ⇄ NN 等価性、正スケーリング商、2 層スキップ、多層 IBP 未使用チェーン、`f64` 丸め安全マージン、変更/不変領域の編集契約、滑らか活性化誤差上界、OOD 再発火・丸め破綻反例 |
| **Transformer・生成モデル・多層 Causal LM** | `TransformerCircuits.lean`, `VAELatent.lean`, `GANGame.lean`, `DiffusionDDIM.lean`, `CausalLMContract.lean`, `MultiLayerCausal.lean` | QK/OV ゲージ不変性、因果マスク、VAE/GAN 直交対称性・Dirac-GAN 発散、DDIM 復元と誤差増幅、LayerNorm 座標結合・中間層未来波及反例 |
| **因果抽象 & 回転部分空間探索（DAS）** | `CausalAbstraction.lean` | 反事実的交換介入の健全性、暗記とアルゴリズムの非識別性反例、直交回転部分空間介入の健全性 |
| **双方向変換・部分再合成（Phase 10）** | `SynthesisSoundness.lean`, `ReverseSynthesisEquiv.lean`, `PartialResynthesis.lean`, `SemanticTransfer.lean`, `ResourceBudget.lean`, `NeuralHLSIntegrated.lean` | 順変換・逆抽出等価性・部分再合成・回転基底への機能移植・資源予算契約・統合健全性 |
| **自然言語・Tokenizer・生成契約（Phase 11）** | `TokenizerSemantics.lean`, `GenerationContract.lean`, `TextCausalExtraction.lean`, `TextPartialResynthesis.lean`, `CrossTokenizerEquiv.lean`, `NaturalLanguageHLSIntegrated.lean` | UTF-8 Byte/BPE 可逆性・BPE 停止性、KV-Cache 停止契約、実テキスト因果抽出、4 層保存部分再合成、異 Tokenizer 文字列等価性、統合健全性 |
| **静的モジュールリンク & 状態保持回路** | `NeuralLinker.lean` | 静的リンク・解放・直交再配置、解析的 $\ell_1$-Farkas・球面 Cauchy-Schwarz 衝突禁止、層間直列結合、トークン間持続ラッチ、ターン境界リセット・最新ターン優先上書き状態機械 |

### 監査スクリプト・観測データ
- [lean-toolchain](lean-toolchain): `leanprover/lean4:v4.36.0`
- [lakefile.toml](lakefile.toml): 独立パッケージ `nerune_formal`（ライブラリ `NeruneVerify`）
- [AuditAxioms.lean](AuditAxioms.lean): 全 88 宣言の `#print axioms` 公理監査スクリプト（`sorryAx` / 独自公理ゼロを検査）
- [run_audit.py](run_audit.py): Lean ビルド・公理監査・IEEE-754 `f64` 数値反例実行・観測バンドル生成スクリプト
- [observations_formal_v0.json](observations_formal_v0.json): 形式検証観測バンドル（定理・反例・TorchLean 互換表・未解決証明義務）

---

## 3. 再現手順

```sh
# 1. Lean 4.36.0 パッケージのビルド（数秒）
lake --dir experiments/formal_verification build

# 2. 全 88 宣言の公理監査（sorryAx / 独自公理ゼロを確認）
lake --dir experiments/formal_verification env lean experiments/formal_verification/AuditAxioms.lean

# 3. ビルド・公理監査・IEEE-754 f64 数値反例・観測バンドル生成を一括実行
python experiments/formal_verification/run_audit.py
```
