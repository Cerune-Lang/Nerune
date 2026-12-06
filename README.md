# Nerune

日本語 | [English](README.en.md)

Nerune（ネルネ）は、[Cerune（セルーン）](https://github.com/Cerune-Lang/Cerune) 向けの実験的な機械学習ライブラリと、学習済みニューラルネットワークの内部構造解析・非破壊な機能追加・プログラムとの双方向変換を検証する実験リポジトリです。

---

## 何を検証しているか（結果と反例の要約）

### 実測で確認できた範囲
- 区分線形（ReLU）MLP の小規模モデルにおいて、Cerune ソース・中間表現・重み間の変換および未使用ユニット枠を用いた局所編集が、事前固定した不変領域 $I$ 上で誤差 $0$（または丸め誤差内）で成立することを確認しました。
- 2 層 Causal Transformer（ランダム初期値学習）では、相関線形プローブだけでは暗記モデルと汎化モデルを区別できない一方、直交回転部分空間探索（DAS, Geiger et al. 2024）による交換介入では汎化モデルの未見異キー一致率が 98.4% に達し、暗記モデルは棄却されました。
- 88.7M 日本語 12 層 Transformer（`Nerune-89M-JA-v0.1.0` およびマルチターン追加学習版 `Multi-Turn-v0.1.0`）では、既存重みを変更せず未使用 FFN 枠と低読込エネルギーの残差部分空間（768 次元中 582 次元、固有値は非ゼロであり厳密な干渉ゼロ空間ではない）へ追加ヘッド・状態保持回路を配置し、非リンク入力でのデッドユニット誤発火を 0 に抑えつつ（10 本長文 PPL: `18.6100 -> 18.6173`）特定トリガ応答とターン解除動作を確認しました。

### 確認された反例と限界
- 定義域内（ID）で不活性と判定したユニットが定義域外（OOD）で再発火する反例、および安全マージンなしの `f64` 丸めによる誤判定。
- Pre-Norm の LayerNorm（$\varepsilon > 0$）を通る座標間結合により、残差空間で直交していても大振幅発火時や最終段正規化下流で他語彙へ波及する現象。
- 多層 Causal Transformer の中間層への局所編集が、下流 Attention を通じて未来トークン位置へ波及する現象（過去位置は因果マスクにより保護）。
- 89M マルチターン実験において、前ターンでモデルが長い反復出力を返した後の 3〜4 ターン目で検出器が登録プロトタイプから外れて不発になる事例、および Hard Negatives 30 件中 1 件で微小ロジット差（`0.007`）により貪欲デコードの分岐が変化した事例。
- 第三者モデル（`openai-community/gpt2`, リビジョン `607a30d7`）での追試では、未使用 FFN 枠追加の等価性（差 `0.0`）と鋭さスケーリング GELU による単発 1 ユニット追加（非リンク 28/28 一致・$\Delta\text{PPL}=0.0$）は成立した一方、外れ値アンカー次元（2 次元で活性化 50.1% 占有）により「重み最小固有空間の除去」は PPL `60.82 -> 3,416` へ崩壊し、ナイーブ ReLU 移植（一致率 `25%`）および L6→L11 層間輸送（生存コサイン `0.37〜0.45`）も不成立となった（詳細: [GPT-2 Small 第三者モデル検証レポート](docs/gpt2-small-third-party-audit.ja.md)）。
- 一般の多層（$L \ge 2$）ネットワークに対する標準形逆抽出や、大規模実世界コーパスでの一般化は未解決です。

---

## 既知の性質と本リポジトリの役割の分離

- 既知の数学的・構造的性質: ReLU の置換・正スケーリング対称性、Attention の $GL(d)$ ゲージ不変性、区間演算（IBP）、Farkas の補題や Cauchy-Schwarz 不等式による非干渉条件、LayerNorm の座標間結合などは既知の性質です。Lean 4 コードは新規数学定理の発見ではなく、これらが編集・結合条件の中で前提漏れなく噛み合うことと反例の構成を抽象順序体上で機械確認する目的で置いています。
- 抽象定理と実モデル保証の境界: Lean 4 で確認した性質は抽象モデル上の条件付き保証であり、`float32`/`float64` 丸め誤差、低読込エネルギー部分空間の非ゼロ残留結合、実データ分布といった実 89M モデルの挙動までを直接証明するものではありません。実モデル側の挙動は有限テスト・ストレス監査による実測として区別しています。
- 本リポジトリの具体的な実装・実験範囲: 既知の性質を組み合わせて、Cerune / Rust / Python 間で同一仕様の変換・監査・非破壊モジュール追加を実装し、89M 実機モデル上の実測データと失敗条件を再現可能な形で記録しています。

---

## 先行研究との具体的な差分

| 先行研究 | 共通点 | 差分・本リポジトリ側の制約 |
| --- | --- | --- |
| Tracr (Lindner et al., 2023) | プログラムから Transformer 重みを構成し正解回路を持つ点 | Tracr はモデル全体を人工構成する。Nerune は自然学習済みモデルの既存重みを変えずに追加枠へ人工回路を共存させるが、追加回路の統計分布は自然学習重みより不自然に疎になりやすい。 |
| InterpBench / SIIT (Gupta et al., 2024) | 既知の因果回路を評価基準にする点 | SIIT は勾配学習で埋め込むため重み分布が自然に近い。Nerune は勾配なしで着脱・3 群対照（ベース / 追加 / 無効化）を作れる反面、追加回路が直交配置で目立ちやすい弱点がある。 |
| DAS / MIB / RAVEL (Geiger 2024, Huang 2024, Mueller 2025) | 因果介入一致率（IIA）で内部表現を検証する点 | これらは評価・局在手法側。Nerune はこれらを解析器として用い、人工回路と自然学習回路の内部差分比較へ接続することを計画している。 |
| Talking Heads / Communication Map (Merullo 2024, Wang 2026) | 重み行列の低ランク結合からヘッド間通信空間を読む点 | Nerune は重み幾何で抽出した空き部分空間を解析だけでなく追加回路の信号輸送路として実機利用し、2 次元除去時の因果アブレーション差を計測している。 |

---

## 目的別ソフトウェア一覧

| 目的 | ツール | 場所 |
| --- | --- | --- |
| GUI で中間表現・回路・対話時の内部状態を見る | Nerune Studio（Rust デスクトップ IDE；89M 対話推論のみ Python/NumPy ワーカー連携） | [`tools/nerune_studio/`](tools/nerune_studio/README.md) |
| 89M モデルの監査・機能追加・ローカル対話を行う | バンドル操作 CLI / ブラウザ対話 UI（Python + NumPy） | [`experiments/model_semantic_ir/`](experiments/model_semantic_ir/README.md) |
| Colab GPU で日本語モデルを学習する | Colab GPU 学習ノートブック（PyTorch T4/L4/A100） | [`colab/nerune_colab_train.ipynb`](colab/nerune_colab_train.ipynb) |
| プログラム ⇄ 中間表現 ⇄ NN の変換・結合・監査を行う | 双方向コンパイラ & CLI（Rust） | [`experiments/bidirectional_compiler/`](experiments/bidirectional_compiler/README.md) |
| Cerune 言語上で ML モデルを実行する | Nerune ライブラリ（Cerune 4 実行経路） | `src/`, `examples/` |
| 構造条件と反例を機械確認する | Lean 4 検証パッケージ（Lean 4.36.0） | [`experiments/formal_verification/`](experiments/formal_verification/README.md) |

---

## クイックスタート

```sh
# 1. Nerune Studio（GUI）を起動
cargo run --release --manifest-path tools/nerune_studio/Cargo.toml

# 2. 公開 89M モデルを取得してローカル対話（全 12 モデルは GitHub Releases models-v0.1.0 に配置）
gh release download models-v0.1.0 --repo Cerune-Lang/Nerune \
  --pattern "Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip" --dir artifacts/models
python experiments/model_semantic_ir/nerune_bundle_cli.py chat \
  artifacts/models/Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip --fast-f32 --stream

# 3. 再現テストの実行
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
(cd experiments/formal_verification && lake build)
```

---

## エコシステムとドキュメント

- エコシステム: [Cerune（セルーン）](https://github.com/Cerune-Lang/Cerune)（言語・実行系） / [Quantelia](https://github.com/Cerune-Lang/Quantelia)（ML 非依存 `f64` 数値計算） / Nerune（ML 実験・変換・検証）
- ドキュメント一覧: [docs/README.md](docs/README.md)
- 進行中の研究計画: [ニューラルネットワーク内部意味差分テストによるモデル意味論発見](docs/neural-linker-standard-specimen-research-plan.ja.md)
- 主な仕様・レポート: [残差空間の接続規約・スキル結合仕様](docs/nabi-ani-specification.ja.md) / [88.7M モデル解剖・機能結合レポート](docs/nobunaga-89m-model-forensics-and-linking.ja.md) / [中間表現仕様](docs/neir-specification.ja.md) / [Colab GPU 学習ブリッジ](docs/colab-gpu-training-bridge.ja.md) / [公開モデル一覧 (`models-v0.1.0`)](https://github.com/Cerune-Lang/Nerune/releases/tag/models-v0.1.0)
- 引用・ライセンス: [CITATION.cff](CITATION.cff) / [REFERENCES.md](REFERENCES.md) / [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) / `MIT OR Apache-2.0`（[LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE), [NOTICE](NOTICE)）
