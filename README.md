# Nerune

日本語 | [English](README.en.md)

**Nerune（ネルネ）** は、[Cerune（セルーン）](https://github.com/Cerune-Lang/Cerune) 向けの実験的機械学習ライブラリ兼、**Source ⇄ 中間表現（NEIR）⇄ ニューラルネットワーク** の双方向変換・解析・非破壊リンク・形式検証を行う研究フレームワークです。

> 本リポジトリは研究段階の実装です。詳細な仕様・到達実績・制約一覧は **[ドキュメント総合案内（`docs/README.md`）](docs/README.md)** に集約しています。

---

## 目的別ソフトウェア一覧

| やりたいこと | 使うツール | 場所 |
| --- | --- | --- |
| **GUI で IR・回路・X-Ray 対話を見る** | **Nerune Studio**（Pure Rust ネイティブ IDE） | [`tools/nerune_studio/`](tools/nerune_studio/README.md) |
| **学習済み 89M モデルを監査・スキルリンク・チャットする** | **Nerune Bundle CLI / Web Chat UI**（Python + NumPy） | [`experiments/model_semantic_ir/`](experiments/model_semantic_ir/README.md) |
| **Colab GPU で日本語モデルを学習する** | **Colab GPU 学習ノートブック**（PyTorch T4/L4/A100） | [`colab/nerune_colab_train.ipynb`](colab/nerune_colab_train.ipynb) |
| **Source ⇄ 3 階層 IR ⇄ NN を変換・リンク・監査する** | **Nerune Compiler & `nerune-neir` CLI**（Rust） | [`experiments/bidirectional_compiler/`](experiments/bidirectional_compiler/README.md) |
| **Cerune 言語上で ML・NABI 回路を動かす** | **Nerune Library**（Cerune 4 実行経路対応） | `src/`, `examples/` |
| **定理と反例を数学的に機械検証する** | **Nerune Formal Verification**（Lean 4.36.0） | [`experiments/formal_verification/`](experiments/formal_verification/README.md) |

---

## クイックスタート

### 1. Nerune Studio（ネイティブ GUI）を起動する
```sh
cargo run --release --manifest-path tools/nerune_studio/Cargo.toml
```

### 2. 公開 89M モデルを取得してローカルでチャットする（PyTorch 不要）
全 12 モデル＋`SHA256SUMS.txt` を **GitHub Releases ([`models-v0.1.0`](https://github.com/Cerune-Lang/Nerune/releases/tag/models-v0.1.0))** で公開しています。

```sh
# マルチターン＋NABI Recency 完成品を取得（全モデル取得は --pattern を省略）
gh release download models-v0.1.0 --repo Cerune-Lang/Nerune \
  --pattern "Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip" --dir artifacts/models

# ローカルチャット（ストリーミング）
python experiments/model_semantic_ir/nerune_bundle_cli.py chat \
  artifacts/models/Nerune-89M-JA-Multi-Turn-v0.1.0-recency.zip --fast-f32 --stream
```

### 3. 各コンポーネントのテストを実行する
```sh
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
python -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v
(cd experiments/formal_verification && lake build)
```

---

## エコシステム

- **[Cerune（セルーン）](https://github.com/Cerune-Lang/Cerune)**: 汎用プログラミング言語・HIR/MIR/SSA/VM 実行系
- **[Quantelia](https://github.com/Cerune-Lang/Quantelia)**: ML 非依存の決定的 `f64` 数値計算・線形代数
- **Nerune（ネルネ）**: ML ライブラリ・双方向コンパイラ & NEIR・Neural Linker（NABI/ANI）・Lean 4 形式検証

---

## 主なドキュメント

- **[ドキュメント総合案内（全 22 文書の分類マップ）](docs/README.md)**
- **[進行中の研究計画：ニューラルネットワーク内部意味差分テストによるモデル意味論発見](docs/neural-linker-standard-specimen-research-plan.ja.md)**
- **[NABI & ANI 正式仕様書](docs/nabi-ani-specification.ja.md)** / **[88.7M モデル解剖・実証レポート](docs/nobunaga-89m-model-forensics-and-linking.ja.md)**
- **[NEIR 仕様書](docs/neir-specification.ja.md)** / **[Semantics 階層と再現可能境界](docs/semantics-and-bidirectionality-taxonomy.ja.md)** / **[Colab GPU 学習ブリッジ](docs/colab-gpu-training-bridge.ja.md)**
- **[Model Semantic IR 人間向け技術ガイド（Phase 1〜5c）](docs/guide/README.ja.md)** / [研究上の問い（Issue #1）](https://github.com/Cerune-Lang/Nerune/issues/1)

---

## 引用 & ライセンス

- 引用情報: [CITATION.cff](CITATION.cff) / [参考文献](REFERENCES.md) / [謝辞・AI 利用の開示](ACKNOWLEDGMENTS.md) / [貢献方法](CONTRIBUTING.md)
- ライセンス: [MIT License](LICENSE-MIT) または [Apache License 2.0](LICENSE-APACHE) のデュアルライセンス（`MIT OR Apache-2.0`）— [LICENSE](LICENSE) / [NOTICE](NOTICE)
