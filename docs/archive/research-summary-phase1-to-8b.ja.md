# Nerune 研究・開発成果総括（Phase 1〜8b）

> [!NOTE]
> **履歴スナップショット（Phase 8b 完了時点）**: 本書は Phase 1〜8b 到達時点の凍結記録です。その後の Phase 9〜11h・NABI/ANI・89M 実機実証・Lean 4 88 宣言・最新研究計画については、[ドキュメント総合案内](../README.md)・[NABI & ANI 正式仕様書](../specs/nabi-ani-specification.ja.md)・[ルート README](../../README.md) を参照してください。

本ドキュメントは、Nerune（[Cerune](https://github.com/Cerune-Lang/Cerune) 向け ML ライブラリ・独立中間表現 **NEIR**・双方向コンパイラ・Lean 4 形式検証基盤）における **Phase 1〜8b** の全到達点、形式証明済み定理・機械検査済み反例、3 言語パリティ、スケーリング実測および未証明事項を 1 枚に総括した索引文書です。

---

## 1. エコシステム責務分離と基盤

| 層 | リポジトリ | 確立した責務・基盤 |
|---|---|---|
| 言語・実行系 | **Cerune** | 汎用言語フロントエンド、HIR (`.ceir`) / MIR / SSA / VM の 4 実行経路、将来の汎用 GPU Compute Target（[設計書](../specs/cerune-gpu-compute-target-design.ja.md)） |
| 数値プリミティブ | **Quantelia** | ML 非依存の決定的 `f64` 数値計算（`matmul_f64`, `transpose_2d_f64`, `matmul_transpose_{a,b}_f64`, `row_softmax_f64`, `row_layer_norm_f64`, `row_rms_norm_f64`, `exp/ln/cos/sqrt`）。`vendor/quantelia/` に同期・整合検証（6 ファイル） |
| ML・IR・検証 | **Nerune** | Tensor 単位 Reverse-Mode AD（`src/autograd/tensor_ad.ceru`、スカラー Tape の $O(N^2)$ コピー解消）、明示状態 PRNG（Park-Miller + Box-Muller）、NEIR v1/v2 (`tensor_graph`)、Rust 双方向コンパイラ、Lean 4 (`v4.36.0`) 形式検証 |

---

## 2. Phase 1〜8b 研究・実装マトリクス

すべての Phase 6a〜8b は「**① Python 理論検証 → ② Cerune 4 経路＋Rust/Python 3 言語再現 → ③ Lean 4 形式検証 → ④ 独立批判的監査 → ⑤ 修正・回帰テスト・CI 固定**」の 5 段階サイクルで実施し、過去の凍結観測 JSON を無変更で保持しています。

| Phase | 対象アーキテクチャ・問い | 主な実証結果（成功） | 観測された限界・反例 | 凍結観測ファイル |
|---|---|---|---|---|
| **1〜3** | 1〜2 層 ReLU MLP・高次元 $d=8..32$・OOD・層間配線 | 置換・正スケーリング正規化、予約デッドユニット再割当てによる $I$ 領域リーク `0.0` | ID dead ユニットの OOD 目覚め（**CE1**）、非孤立列からの下流リーク（**CE2**） | `observations_phase1..3_*.json` |
| **4a〜4c** | 厳密 IR v2・ブラインド発見・FT/再学習比較 | 5 状態ユニット分離、勾配評価 0 回・追加パラメータ 0 での直接編集 | 曲率タスクや密結合での多層逆抽出非一意性（`OPEN-5`） | `observations_phase4*.json` |
| **5a〜5c** | ノイズ・非区分線形曲線・滑らか活性化（GELU/SiLU/Softplus）・深層 4 層 | 鋭さダイヤル $\gamma$ による $\varepsilon$-準 dead 誤差上界、4 層 IBP デッドチェーンの $I$ リーク `0.0` | 非単調極値 $z^*$ の誤差（監査修正済）、ゼロマージン `f64` 丸め破綻（**CE3**） | `observations_phase5*.json` |
| **6a** | Pre-Norm Transformer Block（単一ヘッド） | $GL(d)$ QK/OV 回路ゲージ不変性（`<= 1e-14`）、予約 FFN デッドレーン $I$ リーク `0.0` | `LayerNorm(eps > 0)` のスケール破綻（**CE4**）、`LN2` 座標間結合リーク（**CE5**） | `observations_phase6a.json` |
| **6b** | Multi-Head Causal Attention & KV-Cache | $S_H \ltimes \prod_h (GL \times GL)$ 不変性、厳密下三角因果マスク（未来リーク `0.0`）、KV-Cache 一致 | 非因果 Attention での未来→過去リーク（**CE6**） | `observations_phase6b.json` |
| **7a** | VAE（Reparameterization & ELBO） | 等方・平均モード $O(d_z)$ 対称性、崩壊潜在チャネルの厳密ゼロ寄与・E/I/B | 異方対角 $\sigma$ による $O(d_z)$ 対称性の破れ（**CE7**） | `observations_phase7a.json` |
| **7b** | GAN（Generator / Discriminator / WGAN / Dirac-GAN） | Generator $O(d_z)$ 対称性、合成 $D(G(z))$ の 3 言語パリティ、デッドレーン $I$ リーク `0.0` | Dirac-GAN 同時 GDA の厳密半径発散 $r^2=(1+\eta^2)r_0^2$（**CE8**） | `observations_phase7b.json` |
| **7c** | Diffusion（DDPM 前方 / DDIM $\eta=0$ 逆過程） | 20 ステップ DDIM オラクル復元（`1.33e-15`）、時刻局在デッドレーン編集（早期時刻リーク `0.0`） | 高ノイズ領域 $\bar{\alpha}_t=10^{-4}$ での約 $100\times$ 誤差増幅（**CE9**） | `observations_phase7c.json` |
| **8a** | 学習済み 1 層 Causal Transformer LM ＋ スケーリング実測 | 文脈予測学習正解率 `100%`、学習後重みでの対称性・KV-Cache・T8 デッドレーン編集（$I$ リーク `0.0`） | 最終段 LayerNorm 付き LM ヘッドの非ターゲット語彙リーク（**CE10**） | `observations_phase8a*.json` |
| **8b** | 学習済み 2 層 Induction / Associative Recall LM ＋ 多層スケーリング | 2 層連想検索正解率 `100%`、層別独立ゲージ不変性、最終層 `L1` デッドレーン編集（$I$ リーク `0.0`） | 中間層 `L0` 局所編集が `L1` Causal Attention 経由で未来位置へ波及（**CE11**、過去は `0.0` 保護） | `observations_phase8b*.json` |

---

## 3. Lean 4（`v4.36.0`）形式検証の到達点

ゼロ外部依存パッケージ [`experiments/formal_verification/`](../../experiments/formal_verification/README.md) にて、**38 普遍定理 + 11 機械検査反例 = 49/49 宣言** を検証済みです（`sorryAx`・独自公理ともに **0**、標準カーネル公理のみ）。

- **意味保存・正規化・2 層スキップ**（`SemanticPreservation.lean`）: `T1`, `T2`, `T3a–d`, `T4`
- **IBP・深層デッドチェーン・丸め安全マージン**（`DeadAndIBP.lean`）: `T5`, `T6`, `T7a–b`, `T8`
- **部分コンパイル $(E, I, B)$ 契約・ヒンジ削除**（`EditContract.lean`）: `T9`, `T10`, `T11`
- **滑らか活性化対称性・準 dead 誤差上界**（`SmoothBounds.lean`）: `T12`, `T13`, `T14`
- **Transformer 回路・MHA・Causal Mask**（`TransformerCircuits.lean`）: `T15–T20`, `CE4–CE6`
- **VAE 潜在対称性・崩壊チャネル・KL**（`VAELatent.lean`）: `T21–T24`, `CE7`
- **GAN 均衡・合成保存・Dirac-GAN 発散**（`GANGame.lean`）: `T25–T27`, `CE8`
- **Diffusion / DDIM 復元・軌道不変・誤差増幅**（`DiffusionDDIM.lean`）: `T28–T30`, `CE9`
- **学習済み Causal LM・多層因果閉包・下流波及**（`CausalLMContract.lean`, `MultiLayerCausal.lean`）: `T31–T34`, `CE10–CE11`
- **基礎反例**（`Counterexamples.lean`）: `CE1–CE3`

---

## 4. 検証インフラ・パリティ・CI 状況

| 検証軸 | 現在の規模 | 検証内容 |
|---|---|---|
| **Python テスト** | **49 本** | Phase 1〜8b 全実験、NEIR v1/v2 相互運用、監査修正回帰 |
| **Rust テスト** | **26 本** | `bidirectional_tests` (8) + `neir_tests` (7) + `neir_v2_tests` (11：Transformer / Causal LM / 2 層 Causal LM / VAE / GAN / Diffusion 3 言語パリティ含む) |
| **Cerune 4 経路** | **12 例題** | `run` / `run-mir` / `run-mir --ssa` / `run-vm` バイト完全一致（`scripts/verify_ci.py`） |
| **Lean 4 監査** | **49/49 宣言** | `lake build` + `AuditAxioms.lean` + アーカイブ済み `proof_obligations.lean` 型検査 |
| **CI パイプライン** | **4 ジョブ** | Python / Cerune 4-route / Lean 4 / Rust Bidirectional Compiler すべて自動実行・合格 |

---

## 5. スケーリング実測と GPU 導入判断の結論

詳細は [Phase 8a/8b スケーリング実測・GPU 導入判断レポート](phase8a-causal-transformer-scaling-and-gpu-assessment.ja.md) を参照してください。

- **実測結論**: CPU `f64`（NumPy）では `L=1, T=256, d=128` が `7.92 ms`（`5.24 MB`）、`L=4, T=128, d=128` が `17.30 ms`（`11.53 MB`）と余裕があり、現段階での真のボトルネックは **Cerune 実行系のインタプリタ／VM オーバーヘッド**（`T=4, d=8` で NumPy `0.10 ms` に対し Cerune VM `92.8 ms`）。
- **方針**: GPU 実装は急がず（現時点 No-Go）、① Cerune 側の CPU ネイティブ化・決定的カーネル高速化を優先し、② `T >= 512, d >= 512`（Attention 比率 `> 50%`・CPU 1 forward `> 100 ms`）を実ターゲットにする段階で [Cerune GPU Compute Target 設計](../specs/cerune-gpu-compute-target-design.ja.md) に着手する。

---

## 6. 明示的に未証明・未実装として管理している課題

過剰主張を防ぐため、以下は未解決のまま `observations_formal_v0.json` および NEIR メタデータに明示記録しています。

- **`OPEN-1`**: Cerune 実 AST/HIR 実行意味論 ↔ NEIR コンパイラ健全性の機械化証明
- **`OPEN-2`**: Mathlib による `SmoothActCert ℝ`（Softplus / SiLU / tanh-GELU 極値・導関数）の具体インスタンス化
- **`OPEN-3`**: `FloatLib Binary 11 52` による Quantelia `f64` 演算・超越多項式の厳密丸め誤差証明
- **`OPEN-4`**: Cerune 4 実行経路（IR/MIR/SSA/VM）の `f64` 普遍等価性証明（現状は 12 例題の有限差分検証）
- **`OPEN-5`**: 一般の多層 $L \ge 2$ ネットワークに対する逆抽出標準形・一意性
