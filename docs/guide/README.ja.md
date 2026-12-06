# Model Semantic IR 人間向け技術ガイド（Phase 1〜5c）

[Nerune 文書一覧へ戻る](../README.md) | [全体アーキテクチャ・ロードマップ](../specs/architecture-and-roadmap.ja.md) | [研究設計書](../archive/model-semantic-ir-research-design.ja.md) | [実験ログ・全数値表](../../experiments/model_semantic_ir/README.md)

このガイド集は、**人間自身が Model Semantic IR の数学的背景・実験結果・IR 構造・編集手順・限界を理解し、AI に頼らず自分の手でモデルを読み・編集し・検証できるようにすること**を目的として整備した技術文書群です。

---

## 推奨する読み順

| 順番 | 文書 | 主な内容 | 読後にできるようになること |
| --- | --- | --- | --- |
| 1 | [01. 研究成果の再点検・修正記録・対照実験](01-audit-and-corrections.ja.md) | Phase 1〜5c の批判的監査、バグ修正、3 件の追加対照実験、主張の 6 区分根拠ラベル | どの結果が厳密で、どこに制約・修正があったかを自分で判断できる |
| 2 | [02. プログラマーのための数学的背景解説](02-math-foundations.ja.md) | 区分線形構造、対称性、束、Dead/準 Dead、E/I/B、Shattering、鋭さ $\gamma$、IBP、深層 Dead 鎖 | 数式とコード・配列操作の対応を直感的に追える |
| 3 | [03. Phase 1〜5c 研究解説書](03-research-walkthrough-phase1-5.ja.md) | 各 Phase の問い・仮説・実験設計・実測結果・成功/失敗メカニズム・対応ファイル | なぜこの順序で研究が進み、どこで何が破綻したかを他者へ説明できる |
| 4 | [04. Model Semantic IR 構造仕様](04-ir-specification.ja.md) | 全データ型・フィールド・7 状態・出自・5 メタデータ・世代比較・実測抽出 IR の 1 項目ずつの読み解き | 抽出された IR の中身を自力で読んで重みとの対応を把握できる |
| 5 | [05. IR 編集入門チュートリアル](05-editing-tutorial.ja.md) | 手計算モデル→学習済みモデルでの全 14 手順（実実行出力付き）、API vs 直接編集、失敗調査と拒否 | 自分の手で編集パラメータを変え、予測・書き戻し・検証・拒否ができる |
| 6 | [06. Python 実験 API リファレンス](06-api-reference-python.ja.md) | 全 Python 抽出・編集・検証 API の正確なシグネチャ・変更重み・前提・保証・コスト・失敗挙動 | 目的に合う Python 実験 API を正確に呼び出せる |
| 7 | [07. Cerune / Quantelia API リファレンス](07-api-reference-cerune.ja.md) | Nerune `semantic_ir.ceru` と Quantelia 5 モジュールの全型・関数、Python との差分・未実装一覧 | Cerune / Quantelia で今できること・未実装なことを正確に把握できる |
| 8 | [08. 編集手法の選択ガイド](08-method-selection-guide.ja.md) | 7 手法の 10 軸比較、意思決定フローチャート、編集を拒否すべき条件 | 状況に応じて最適な編集手法または拒否を自分で選択できる |
| 9 | [09. 既知の制約・適用不能条件・未解決課題](09-limitations-and-open-questions.ja.md) | 失敗条件一覧、保証対象外・未検証範囲、次の研究課題候補、エコシステム還元の現状 | 今後の研究方針と過大主張の境界を自分で判断できる |

---

## まず手を動かして確認できる実行サンプル

パラメータを 1 行書き換えるだけで、抽出 IR・重み差分・事前固定 $(E, I, B)$ 検証・失敗時の安全な拒否をそのまま試せます。

```powershell
# 1. Python 対話確認チュートリアル（手計算モデル＋学習済み曲線モデルの失敗拒否）
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/tutorial_walkthrough.py

# 2. 全 29 件の Python 自動回帰テスト（Phase 1〜5c＋監査修正）
experiments/model_semantic_ir/.venv/Scripts/python.exe -m unittest discover -s experiments/model_semantic_ir -p "test_*.py" -v

# 3. Cerune 実装（Nerune IR v2）の 4 実行経路検証
cerune run examples/model_semantic_ir_v2.ceru
cerune run-mir examples/model_semantic_ir_v2.ceru --ssa
cerune run-vm examples/model_semantic_ir_v2.ceru

# 4. Quantelia（汎用数値・区間演算・誤差階層）の検証（Quantelia リポジトリルートにて）
cerune run examples/observable_numerics.ceru

# 5. 最小双方向コンパイラ実験ハーネス（実 Cerune HIR ⇄ IR ⇄ ReLU MLP）のテストと観測バンドル生成
cargo test --manifest-path experiments/bidirectional_compiler/Cargo.toml
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml
```
