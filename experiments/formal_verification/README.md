# Nerune Lean 4 検証パッケージ（`experiments/formal_verification`）

Nerune（ネルネ）で扱う変換・局所編集・静的結合の前提条件と失敗反例を、外部ライブラリなし（`mathlib4` 非依存）の Lean 4 (`v4.36.0`) カーネルで機械確認するための独立パッケージです。

---

## 1. 既知の数学的性質と本パッケージの役割

- 本パッケージで機械化している中心的な性質（ReLU の置換・正スケーリング対称性、区間演算 IBP、Farkas の補題や Cauchy-Schwarz 不等式による非干渉条件、Attention の $GL(d)$ ゲージ不変性、Causal Mask の未来非参照、LayerNorm の座標間結合など）は、**既知の数学的・アーキテクチャ的性質**であり、新しい数学定理の発見を主張するものではありません。
- 本パッケージの目的は、(1) 編集・リンク仕様の中で前提条件の抜け漏れがないことを形式的に確認すること、および (2) 「どういう条件が欠けると壊れるか」という**反例**を機械検査付きで固定することにあります。
- ツールチェーンは [TorchLean](https://github.com/lean-dojo/TorchLean) と同一の `leanprover/lean4:v4.36.0` を使用しています（詳細: [TorchLean 連携調査](../../docs/specs/torchlean-formal-verification.ja.md)）。

---

## 2. 検証の区分（証明済み・有限実験・未証明の境界）

| 区分 | 手段 | 保証する範囲 |
| --- | --- | --- |
| 構造条件の機械確認 | Lean 4 カーネル（`AuditAxioms.lean` で `sorryAx`・独自公理ゼロを確認） | 抽象順序体 $F^d$ または有界箱 $[-R, R]^d$ 上で、明記した前提のもとで成り立つ代数的性質および具体的な反例 |
| 有限データでの実測確認 | Rust / Python テストおよび Cerune 4 経路比較 | 具体的な学習済み・コンパイル済み重みに対する数値誤差・誤発火・KV-Cache 一致の回帰確認 |
| 未証明のまま残る課題 | 未機械化（証明済みとして扱わない） | Cerune 実 HIR/Source 実行意味論との結合、超越関数・導関数の実数解析、IEEE-754 `f64` 演算の厳密丸め証明、Cerune 4 経路の普遍等価性、多層 $L \ge 2$ 一般逆抽出標準形、ホスト言語 UTF-8 精錬（[Phase 11 要件・監査](../../docs/archive/phase11-cerune-requirements-and-audit.ja.md)） |

---

## 3. 機械検査している主な反例（失敗条件の境界）

成功条件だけでなく、以下の破綻事例を明示的に反例として形式化しています。

- 定義域内（ID）で不活性と判定したユニットが定義域外（OOD）で再発火する反例（`Counterexamples.lean`）
- 列隔離を満たさない中間層チャネルへの編集が下流活性ユニットへ漏洩する反例（`Counterexamples.lean`）
- 安全マージンを持たない `f64` 判定が丸め誤差で破綻する反例（`Counterexamples.lean` + `run_audit.py` の実 IEEE-754 数値反例）
- Pre-Norm の LayerNorm（$\varepsilon > 0$）および最終段 LayerNorm が他座標・他語彙へ波及する反例（`TransformerCircuits.lean`, `CausalLMContract.lean`）
- 非因果 Attention の未来→過去リーク、および多層 Causal Transformer の中間層編集が下流 Attention 経由で未来位置へ波及する反例（`TransformerCircuits.lean`, `MultiLayerCausal.lean`）
- 訓練データ上で正答率 100% でも、暗記ルックアップと一般化アルゴリズムを反事実介入なしでは区別できない反例（`CausalAbstraction.lean`）
- 異方対角分散での VAE 直交対称性の破れ、Dirac-GAN 同時 GDA の発散、DDIM 高ノイズ領域での誤差増幅（`VAELatent.lean`, `GANGame.lean`, `DiffusionDDIM.lean`）
- Naive Independent IBP のラッピング効果（同一 ReLU 関数上で非ゼロ上界 `1 ≠ 0`）、任意の非自明順序体上で普遍一致かつ L0 置換・スケール非同値な深層 ReLU 隠れ対称性（`OPEN-5`）、および AlphaEdit 零空間更新が未見直交 OOD キーへ漏洩する反例（`BidirectionalDiffVerify.lean`: `CE17`〜`CE19`）
- ReLU の `[0, 1]` 勾配仮定が非単調な `tanh-GELU`（`4504 > 4000`）・`SiLU`（`4397 > 4000`）で過小評価・非健全となる反例（`SmoothDiffVerify.lean`: `CE20`）
- 無スケール残差ループ（$\alpha=1$）の指数発散 vs DeepLoop スケール（$\alpha=1/4$）、および有限格子で 100% 合格する iWSP 候補が連続内点で破綻する反例（`LoopedTransformer.lean`: `CE21`, `CE22`）
- 相殺されたキンク点上での微小摂動による不安定発火、LayerNorm 基準の加算ゲートが RMSNorm BOS ノルムスパイクで 3× 誤発火する反例、固定展開 $r=1\dots 4$ で厳密一致する非縮小ループが $r=5,6$ で破綻する弾性深さエイリアシング、重み空間の深層冗長膨張による隠れ対称性増大、ゼロオフセット除去による節点凍結（ミニマックス誤差 $\ge 1/3$）、単層 SwiGLU 錐拡大 OOD 漏洩 vs 二層 Zero-Rail、および無関係分散によるブラインド PC1 支配（`SemanticSimplify.lean`, `Cycle3Theory.lean`: `CE23`〜`CE29`、統合 5 ファミリー分類は [`counterexample_taxonomy.json`](counterexample_taxonomy.json)）

---

## 4. モジュール構成（`NeruneVerify/`）

| 領域 | モジュール | 扱っている前提と契約 |
| --- | --- | --- |
| 基礎 | `OrderedField.lean`, `Vectors.lean` | 順序体、絶対値、ReLU、内積、$L_1$ ノルム、Holder 不等式 |
| MLP 変換・IBP・局所編集 | `SemanticPreservation.lean`, `DeadAndIBP.lean`, `EditContract.lean`, `SmoothBounds.lean`, `Counterexamples.lean` | HIR/IR ⇄ MLP 等価性、正スケーリング商、多層 IBP 未使用チェーン、丸め安全余裕、変更/不変領域 $(E,I,B)$ 契約、滑らか活性化誤差上界 |
| Transformer・生成モデル | `TransformerCircuits.lean`, `VAELatent.lean`, `GANGame.lean`, `DiffusionDDIM.lean`, `CausalLMContract.lean`, `MultiLayerCausal.lean` | QK/OV ゲージ不変性、因果マスク、VAE/GAN/DDIM の対称性と反例、多層因果閉包 |
| 因果抽象 & DAS | `CausalAbstraction.lean` | 反事実的交換介入の健全性、直交回転部分空間介入 |
| 変換・再合成・Tokenizer | `SynthesisSoundness.lean`, `ReverseSynthesisEquiv.lean`, `PartialResynthesis.lean`, `SemanticTransfer.lean`, `ResourceBudget.lean`, `NeuralHLSIntegrated.lean`, `TokenizerSemantics.lean`, `GenerationContract.lean`, `TextCausalExtraction.lean`, `TextPartialResynthesis.lean`, `CrossTokenizerEquiv.lean`, `NaturalLanguageHLSIntegrated.lean` | 順変換・逆抽出・部分再合成・回転基底移植・Tokenizer 可逆性・KV-Cache 停止契約 |
| 静的結合 & 状態保持回路 | `NeuralLinker.lean` | 静的リンク・解放・直交再配置、$\ell_1$-Farkas / 球面 Cauchy-Schwarz 衝突禁止、層間直列結合、トークン間・ターン間の状態保持回路 |
| 基礎理論上界 & 反例コア | `FoundationalBounds.lean` | 柱 1〜3 の 2 段階制約付き残差干渉上界と無制約幾何平均の外れ値反例、斉次ゲートスケール不変性と加算バイアス跳ね上がり反例、RMSNorm 動径ヤコビアン零空間、バスラッチ線形 Value 漏洩等式とゼロレールシンク減衰上界 |
| 双方向差分検証 & 隠れ対称性 | `BidirectionalDiffVerify.lean` | 任意深さ ReLU パススルー・スキップ対（`T86`）、ReluDiff Coupled Diff-IBP 健全性（`T87`）、SISM 残差吸収健全性（`T88`）、VeryDiff Margin Top-1 等価性（`T89`）、トロピカル分解（`T90`）、AlphaEdit 逐次零空間保存（`T91`）、および Naive IBP ラッピング・深層 ReLU 隠れ対称性・零空間 OOD 漏洩の 3 反例（`CE17`〜`CE19`） |
| 滑らか活性化 & `SwiGLU` 差分検証 | `SmoothDiffVerify.lean` | 4 隅閉区間乗算による MVT 滑らか活性化 Coupled Diff-IBP（`T92`）、2 次タイトな中央勾配 Smooth Diff-Zonotope（`T93`）、Read-Only `SwiGLU` 残差オーバーレイ厳密相殺＋双線形包囲（`T94`）、無バイアス斉次 `SwiGLU` ノルムスパイク負裾収縮（`T95`）、および ReLU `[0,1]` 勾配仮定破綻反例（`CE20`） |
| Looped Transformer & Verified-iWSP | `LoopedTransformer.lean` | 任意深さ摂動等比上界（`T96`）、Banach 縮小全深さ均一上界（`T97`）、残差ループ Lipschitz 上界（`T98`）、動的 Exit Gate 誤差上界（`T99`）、入力注入付き重み共有帰納保存（`T100`）、無スケール残差発散 vs DeepLoop（`CE21`）、および iWSP 有限格子過適合反証（`CE22`） |
| Semantic IR 等価単純化 & 反例予測 | `SemanticSimplify.lean` | 深さ 2→1 厳密展開（`T101` クリップ・`T102` 正シフト・`T103` ハット）、正スケーリング正規化と半球反転（`T104`）、共線バンドル統合と相殺キンク除去（`T105`）、単純化合成の三角不等式（`T106`）、二層標準形 IR ゼロオフセット保持の厳密性と往復健全性（`T107`・`T108`）、および 5 ファミリー分類からの新規予測反例 5 件（`CE23`〜`CE27`） |
| Cycle 3 理論・構造ソルバ・Zero-Rail・逐次分離 | `Cycle3Theory.lean` | HI-SISM 反平行 ReLU 残差健全性（`T109`）、VarPro 活性集合アフィン消去の厳密性（`T110`）、多分岐 SwiGLU 負の錐マージン収縮＋Two-Layer Zero-Rail 乗法消去（`T111`）、逐次直交デフレーション不変性（`T112`）、および単層錐拡大 OOD 漏洩（`CE28`）・無関係分散 PC1 支配（`CE29`）（全 **145/145 宣言**中 116 定理・29 反例、`sorryAx` ゼロ） |

---

## 5. 再現手順

```sh
# 1. Lean 4.36.0 パッケージのビルド
lake --dir experiments/formal_verification build

# 2. 公理監査（sorryAx / 独自公理ゼロを確認）
lake --dir experiments/formal_verification env lean experiments/formal_verification/AuditAxioms.lean

# 3. ビルド・公理監査・IEEE-754 f64 数値反例・観測バンドル生成を一括実行
python experiments/formal_verification/run_audit.py
```
