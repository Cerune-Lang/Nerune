# 検証実験

Nerune 本体の Cerune 実装・通常サンプルとは分けて、研究仮説・表現設計・外部エコシステムによる検証実験を置きます。各フォルダに対象範囲、必要なツール、実行手順、観測結果の記録を保持します。

| 実験 | 内容 |
| --- | --- |
| [model_semantic_ir](model_semantic_ir/README.md) | [Issue #1](https://github.com/Cerune-Lang/Nerune/issues/1) に基づく、小規模 ReLU MLP からの Model Semantic IR 抽出・事前固定2集合による双方向編集テスト（2D 区分領域分類・2D 区分線形回帰の並走、Stage 1 解析的パッチと Stage 2 IR 制約付き最小変更ソルバの比較） |

設計の背景と関連研究の位置づけは [Model Semantic IR 研究設計](../docs/archive/model-semantic-ir-research-design.ja.md) を参照してください。
