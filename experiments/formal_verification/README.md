# Nerune 形式検証実験パッケージ（`experiments/formal_verification`）

Nerune（ネルネ）の双方向コンパイラ・編集契約・IBP・滑らか活性化境界・Transformer/VAE/GAN/Diffusion・因果抽象（DAS）・Neural HLS・Tokenizer・**Neural Linker & NABI 状態機械（BOS-Sink / SR-Latch / BOS-Clock Recency）**を対象とした、**独立した Lean 4 (`v4.36.0`) 形式検証パッケージ**です。

- **ゼロ外部依存・ゼロ `sorry`・ゼロ独自公理**: `mathlib4` や LibTorch を持ち込まず、Lean 4 カーネルのみで **27 モジュール・76 普遍定理（T1〜T72）+ 12 機械検証反例（CE1〜CE12）= 88/88 宣言 clean** を数秒で機械検証します。
- **Cerune / Quantelia との責務分離**: Cerune（セルーン）本体の Lean 検証基盤や Quantelia には手を入れず、Nerune の検証層として独立しています。
- **TorchLean とのツールチェーン整合**: [TorchLean](https://github.com/lean-dojo/TorchLean) と同一の `leanprover/lean4:v4.36.0` を採用しています。詳細調査と変換境界分析は [TorchLean 連携・形式検証設計メモ](../../docs/torchlean-formal-verification.ja.md) を参照してください。

---

## 1. 有限評価点テストと全称数学的証明の厳密な区別

| 検証区分 | 実行系 | 保証範囲 | 本リポジトリでの実体 |
| --- | --- | --- | --- |
| **全称数学的証明** (`universal_mathematical_proof`) | Lean 4.36.0 カーネル | 連続空間 $\forall x \in F^d$ または $\forall x \in [-R, R]^d$（非可算無限点）に対する構造的・代数的健全性 | 本パッケージ `NeruneVerify`（**76 普遍定理 T1〜T72 + 12 反例 CE1〜CE12 = 88/88 宣言**、`sorryAx` / 独自公理ゼロ） |
| **有限評価点差分テスト** (`finite_grid_differential_testing`) | Rust `cargo test` + Python `unittest` + Cerune 4 経路 | 具体的な学習済み・コンパイル済み重みに対する有限点・実機バンドル回帰検査（全空間の証明ではない） | Rust 50 統合テスト / Python 88 テスト / Cerune 16 例題 4 経路一致 |
| **未解決の証明義務** (`unproven_open_obligation`) | 未証明 | まだ機械証明されていない境界・超越関数・浮動小数点丸め誤差・4 経路等価性・多層 $L \ge 2$ 一般逆抽出（**証明済みとして扱わない**） | `OPEN-1`〜`OPEN-6`（[Phase 11 要件・監査](../../docs/phase11-cerune-requirements-and-audit.ja.md) / `observations_formal_v0.json`） |

---

## 2. モジュール構成と検証済み領域（27 モジュール・88/88 宣言）

| 領域 | Lean 4 モジュール（`NeruneVerify/`） | 主な定理・反例 |
| --- | --- | --- |
| **順序体・ベクトル基礎** | `OrderedField.lean`, `Vectors.lean` | `LinearOrderedField`、絶対値、`ReLU`、内積・$L_1$ ノルム・Holder 不等式 |
| **意味保存・IBP・部分コンパイル契約** | `SemanticPreservation.lean`, `DeadAndIBP.lean`, `EditContract.lean`, `SmoothBounds.lean`, `Counterexamples.lean` | **T1〜T14**, **CE1〜CE3**（HIR/IR ⇄ NN、$\mathbb{R}_+^*$ 商、2 層スキップ、多層 IBP デッド鎖、T8 `f64` 安全マージン、$(E,I,B)$ 編集契約、滑らか活性化誤差上界） |
| **Transformer・生成モデル・多層 Causal LM** | `TransformerCircuits.lean`, `VAELatent.lean`, `GANGame.lean`, `DiffusionDDIM.lean`, `CausalLMContract.lean`, `MultiLayerCausal.lean` | **T15〜T34**, **CE4〜CE11**（QK/OV ゲージ不変性、Causal Mask、VAE/GAN $O(d_z)$・Dirac-GAN 発散、DDIM 復元と誤差増幅、LayerNorm 結合反例、中間層未来波及反例） |
| **因果抽象 & DAS** | `CausalAbstraction.lean` | **T35〜T36**, **CE12**（反事実的交換介入健全性、暗記モデル非識別性反例、直交回転部分空間 DAS 健全性） |
| **Neural HLS（Phase 10）** | `SynthesisSoundness.lean`, `ReverseSynthesisEquiv.lean`, `PartialResynthesis.lean`, `SemanticTransfer.lean`, `ResourceBudget.lean`, `NeuralHLSIntegrated.lean` | **T37〜T49**（順合成・逆合成 SEC・部分再合成・回転基底意味移植・資源予算契約・統合健全性） |
| **自然言語 HLS & Tokenizer（Phase 11）** | `TokenizerSemantics.lean`, `GenerationContract.lean`, `TextCausalExtraction.lean`, `TextPartialResynthesis.lean`, `CrossTokenizerEquiv.lean`, `NaturalLanguageHLSIntegrated.lean` | **T50〜T63**（UTF-8 Byte/BPE 可逆性・BPE 停止性、KV-Cache 停止契約、実テキスト因果抽出、4 層保存部分再合成、異 Tokenizer 文字列 SEC、End-to-End 統合） |
| **Neural Linker & NABI 状態機械** | `NeuralLinker.lean` | **T64〜T72**（静的リンク・解放・直交再配置、解析的 $\ell_1$-Farkas・球面 Cauchy-Schwarz 衝突禁止、層間直列合成、BOS-Sink 持続バスラッチ、マルチターン SR-Latch、BOS-Clock Recency SR-Latch） |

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
