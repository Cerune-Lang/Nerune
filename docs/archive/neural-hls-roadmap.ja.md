# Neural HLS 研究ロードマップ（既存成果との対応と今後の計画）

> [!NOTE]
> **履歴スナップショット（Phase 10h 完了時点）**: 本書は Phase 10h 完了時点の凍結記録です。以降の Phase 11a〜11h（自然言語 HLS）・89M NABI/ANI・新研究計画については、[ドキュメント総合案内](../README.md)・[NABI & ANI 正式仕様書](../specs/nabi-ani-specification.ja.md)・[内部意味差分テスト研究計画](../neural-linker-standard-specimen-research-plan.ja.md) を参照してください。

> [!IMPORTANT]
> 本ドキュメントは **「実装・検証済みの成果（Phase 1〜10h 全フェーズ完了）」** と **「未解決のまま管理する制約（`OPEN-1`〜`OPEN-5` および大規模スケーリング境界）」** を厳密に区別して記録する。

---

## 1. 既存成果（Phase 1〜9b）と Neural HLS の対応

Phase 1〜9b の基盤成果（40 定理 + 12 反例）に加え、Phase 10a〜10h の完了により **53 普遍定理（T1〜T49）+ 12 機械検査反例（CE1〜CE12）= 65/65 宣言 clean**、Python テスト **68 本**、Rust テスト **32 本**、Cerune 4 経路 **12 例題** がすべて CI 上で検証済みとなった（Phase 1〜8b の詳細は [成果総括](research-summary-phase1-to-8b.ja.md)）。

| 完了 Phase | Neural HLS 上の位置づけ | 到達した具体成果 |
| --- | --- | --- |
| **Phase 1〜4c** | **S1 回路合成・逆合成・部分再合成（B1–B3）** | 1–2 層 ReLU MLP と Cerune HIR / NEIR の双方向変換、$(E,I,B)$ 事前凍結契約、勾配 0 回・追加パラメータ 0 の直接編集 |
| **Phase 5a〜5c** | **滑らか活性化・深層資源管理・丸め安全マージン** | Softplus/SiLU/tanh-GELU 誤差上界（T12–T14）、4 層 IBP デッドチェーン、T8 `f64` 丸め安全マージン（CE3 修正） |
| **Phase 6a〜7c** | **S0 `tensor_graph`・モダンアーキテクチャ基盤** | Transformer（QK/OV ゲージ・Causal MHA・KV-Cache）・VAE・GAN・Diffusion（DDPM/DDIM）の Cerune 4 経路 ⇄ Rust ⇄ Python 3 言語パリティ、CE4–CE9 |
| **Phase 8a〜8b** | **学習済み多層 Causal LM 検証・スケーリング実測** | 1 層・2 層 Induction LM（正解率 100%）、CE10（最終 LN 語彙結合）・CE11（中間層編集の下流因果波及）、CPU/GPU 定量判定（現スケールは CPU 余裕・Cerune 実行系最適化優先） |
| **Phase 9a〜9b** | **S2 因果アルゴリズム抽出・DAS 部分空間回復（B4 の原型）** | 正式意味論仕様書、`nerune-neir explain`、合成モデル 100% IIA vs 暗記モデル CE12（2.1% IIA）、ランダム初期値学習モデルでの 3 者比較（$P=I$ `26.6%` vs 固定座標 rank-6 `53.1%` vs DAS 回転 rank-6 **`98.4%`**）、Lean T35–T36 |

---

## 2. 今後の研究ロードマップ（Phase 10a〜10h：提案）

すべての Phase は従来どおり **5 段階サイクル（① 理論・Python 検証 → ② 双方向コンパイラ・独立再現 → ③ Lean 4 形式検証 → ④ 独立批判的監査 → ⑤ 修正・回帰・CI 固定）** で進める。

| Phase | 状態 | 研究テーマ | 主な目標・検証対象 |
| --- | --- | --- | --- |
| **10a** | **完了** | **Neural HLS の概念・定義・関連研究の整理** | [概念定義](../specs/neural-hls.ja.md)・[形式モデル](../specs/neural-hls-formal-model.ja.md)・本ロードマップ・Tracr 系関連研究の整理 |
| **10b** | **完了** | **Issue #2 によるランダム検証基盤（+ 10b.1 JSON 正規化統一）** | [Issue #2](https://github.com/Cerune-Lang/Nerune/issues/2)：Rust ランダム Cerune/モデル/DAG・Stateful 操作列・逆操作・Dead Lane 枯渇・境界値/不正 NEIR Fuzzing（`property_fuzz_tests.rs` 6 本）＋ Python 独立 NumPy/Rust CLI 差分テスト・ランダム因果介入・最小反例縮小器（`phase10b_random_differential.py`）。**Phase 10b.1** にて Python `neir_io.py` に Rust `serde_json` (`ryu`) 互換の浮動小数点正規化（`10^-5` 帯の固定小数表記 `0.00001`・`e-6` 以降の指数表記統一、`dumps_canonical_neir_json` / `sign_neir_v2_canonical`）を実装し、`1e-5` / `1.5e-5` / `1e-6` / `1e-12` を含む 8 試行の Python 生成 `.neir` で Rust CLI との **SHA-256 バイト完全一致＆評価差分 `4.44e-16`** を確認 |
| **10c** | **完了** | **合成時の資源割当て・コストモデル** | CPWL MLP・Transformer `tensor_graph` の統一リソースコスト（`param_count`, `activation_floats`, `static_memory_bytes`, `estimated_flops`, `reserved_dead_lanes`）、事前予算判定・逐次デッドレーン枯渇予測（`phase10c_resource_cost_model.py` + Rust `NeirV2Document::estimate_resource_cost`）、Lean 4 定理 **T37–T38**（資源予算単調性・デッドレーン保存/枯渇境界、累計 54/54 宣言 clean） |
| **10d** | **完了** | **高レベルアルゴリズムから Transformer への合成** | S2 `AlgorithmicSpec`（`associative_recall` 2 層、`first_token_copy` 1 層、`prev_token_echo` 1 層）から Phase 10c 予算ガード付きで Transformer 重み＋NEIR v2 `tensor_graph` を自動合成（`phase10d_algo_to_transformer_synth.py`）。3 アルゴリズムすべて未見 64 系列正解率 `100.0%`、`associative_recall` IIA `100.0%`、Rust `nerune-neir eval` との SHA-256 バイト一致＆出力差分 `<= 1e-12` を確認（クロス検証により Rust `DagActivation` の `re_l_u`/`si_l_u`/`g_e_l_u` 誤シリアライズも発見・修正）。Lean 4 定理 **T39–T40**（累計 56/56 宣言 clean） |
| **10e** | **完了** | **学習済み Transformer からのアルゴリズム逆合成** | ランダム初期値から勾配学習した Transformer（Model B：`d=16, 2 heads`）に対し、自動ヘッド役割発見＋DAS 直交部分空間分解（$U^\top U = I_6$）で S2 `associative_recall` へ逆合成し、Phase 10d 順合成 Model A（`d=18, 1 head`）との **Semantic Equivalence Checking** を実施（`equivalent=True`, 未見 I/O 一致率 `100.0%`, Model A IIA `100.0%`, Model B DAS IIA `96.9%`・非一致スロット制御 `100.0%`）。負例検証では CE12 暗記モデル（訓練データ上 `100%` 正解でも IIA `5.5%` で拒否）・別仕様（`first_token_copy`）・未学習モデルをすべて明示拒否。さらに B4 閉ループ往復（`Model B -> S2 Spec -> NEIR v2 Model A'`）で Rust `nerune-neir` CLI との SHA-256 バイト一致＆評価誤差 `1.69e-14` を確認。Lean 4 定理 **T41–T42**（累計 58/58 宣言 clean） |
| **10f** | **完了** | **アルゴリズム単位の部分再合成** | S2 `associative_recall` Transformer に対し、勾配学習 0 回・追加パラメータ 0 のアルゴリズム単位部分再合成 2 種を実装（`phase10f_partial_resynthesis.py`）：① キー照合スワップ（`0 <-> 1`、Layer 1 `w_q` のみ編集・Layer 0 凍結で CE11 回避、`E` 正解率 `100.0%`、`I` ロジット差分 `0.0`、2 回適用で完全復元）、② 条件付き値上書き（`val == 2 -> 4`、最終層予約デッド FFN レーン 1 本へ割当て、`E` 正解率 `100.0%`、`I` 全 `[T,V]` 行列差分 `0.0`）。CE10（最終 LN）・CE11（中間層配置）・使用済みレーン再利用を明示拒否し、両パッチとも Rust `nerune-neir` CLI で SHA-256 バイト一致＆誤差 `8.88e-16` を確認。Lean 4 定理 **T43–T44**（累計 60/60 宣言 clean） |
| **10g** | **完了** | **異なるモデル間の意味移植** | 学習済みモデル B（`L=2, d=16, H=2`）から逆合成した S2 `associative_recall` を、幅・深さ・基底がすべて異なる別モデル T（`L=3, d=24, H=1`、平均保存直交基底 $Q^\top Q = I, Q\mathbf{1} = \mathbf{1}$）へ移植（`phase10g_semantic_transfer.py`）。移植後モデル T は元モデル B と未見 I/O 一致率 `100.0%`、回転部分空間 $U_T = Q^\top U_{\text{std}}$ で IIA `100.0%`・制御 `100.0%`（未回転標準基底では `23.4%` に低下）、さらに回転基底のまま Layer 2 への条件上書き部分再合成で $E$ 正解率 `100.0%`・$I$ 全行列差分 `0.0` を達成。CE12 暗記ソースおよび非平均保存基底 $Q$ を明示拒否し、移植前後の 3 層 `d=24` モデルとも Rust `nerune-neir` CLI で SHA-256 バイト一致＆誤差 `6.94e-14` / `6.52e-13` を確認。Lean 4 定理 **T45–T46**（累計 62/62 宣言 clean） |
| **10h** | **完了** | **合成・逆合成・編集契約の統合形式検証** | Phase 10c〜10g を単一エンドツーエンド検証へ統合（`phase10h_integrated_hls_pipeline.py`）：学習済みモデル B → 逆合成 → 予算ガード付き異種アーキテクチャ移植（`L=3, d=24`, 回転基底 $Q$）→ 回転基底上の最終層部分再合成（`val == 2 -> 4`）を一貫実行し、元モデルとの I/O 一致 `100.0%`・回転 IIA `100.0%`・$E$ 正解率 `100.0%`・$I$ 全行列差分 `0.0`・デッドレーン保存 `48 -> 47`・Rust `nerune-neir` CLI の SHA-256 一致＆誤差 `4.65e-13`・全 3 種のフェイルクローズ拒否（CE12・予算超過・無効レーン）を確認。Lean 4 統合定理 **T47（エンドツーエンド健全性）・T48（フェイルクローズ安全性）・T49（`OPEN-3` `f64` 丸めマージンと部分再合成不変性の橋渡し）** を証明（累計 **65/65 宣言 clean：53 普遍定理 + 12 反例**、`OPEN-1`〜`OPEN-5` の残課題は明示管理を継続） |

---

## 3. 未解決のまま管理する制約（過剰主張の防止）

- **大規模実世界モデルへのスケーリング**: 現在の検証は小〜中規模（$d \le 128, T \le 256, L \le 4$）に限定される。大規模モデルへの拡張には Cerune 側 CPU ネイティブ実行化および将来的な [GPU Compute Target](../specs/cerune-gpu-compute-target-design.ja.md)（`T >= 512, d >= 512` 基準）が必要。
- **任意モデルの完全自動逆コンパイル**: 暗記モデル（CE12）や非一意な密表現（`OPEN-5`）では、因果整合（IIA）を満たさない限り高位アルゴリズムを断定せず、明示的に拒否する契約を維持する。
