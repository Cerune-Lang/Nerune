# Nerune Studio（`nerune-studio`）

[Nerune ドキュメント案内](../../docs/README.md) | [NABI & ANI 正式仕様書](../../docs/nabi-ani-specification.ja.md) | [ルート README](../../README.md)

**Pure Rust（`egui` / `eframe` 0.31）** による、**Nerune（ネルネ）** 向けクロスプラットフォーム ネイティブデスクトップ IDE 兼可視化ビューワーです（Windows / macOS / Linux 対応・Node.js 不要）。

`nerune-bidir-exp` をプロセス内直接リンクしており（Source ⇄ IR ⇄ NN のコンパイル・逆抽出・検証はサブプロセス遅延ゼロのミリ秒応答）、以下の **4 つの統合ワークスペース** を提供します。

---

## 1. 4 つの統合ワークスペース

1. **1. Source ⇄ 3-Tier IR ⇄ NN IDE**
   - Cerune（セルーン）`.ceru` ソース（または S2 `.arir` / S1 `.ciir`）をライブ編集し、`Ctrl+Enter` で `S2 .arir → S1 .ciir → S0 .opir` の 3 階層コンパイルと数値等価検証（`<= 1e-12`）を即時実行。
   - **自動フィット `S0 .opir Tensor DAG`**、**2D CPWL 決定面 & 超平面キンク線（マウスプローブ付き）**、**`ReLUMLP` 重みヒートマップ（`W1 | b1 | w2` + Dead レーン識別）**、および **逆抽出 `.ceru`** を 1 画面で同時表示。
2. **2. Neural Linker（Theorem T67）**
   - 2 つの `.ciir` モジュールを `RequireAnalyticDisjoint`（Theorem T67 解析的 $\ell_1$-Farkas 証明書）・`RejectOverlap`・`AllowAdditive` の各ポリシーで対話的にリンク検証し、合成後の 2D ジオメトリをライブ可視化。
3. **3. 89M NABI Circuit Map**
   - `artifacts/models/` 配下の展開済み `nerune-tiny-chat-bundle-v1` バンドルを自動検出し、全 12 層の `layer_n_heads`（Watch / Clock / SR-Latch シャード）と `layer_d_ff` プール・層間スキル配線（`L6/L7 → L8 → L9 → L10 → L11`）を可視化。
   - ワンクリックで **Pure Rust SHA-256 独立監査**（`verify_tiny_chat_bundle_dir`）を実行可能。
4. **4. Chat & Live X-Ray**
   - ローカル 89M バンドルとの対話（単発 / マルチターン履歴切替、`Nerune 自己紹介`・`Cerune 紹介`・`織田信長`・`Hard Neg: 明智光秀`・`富士山` 検証プリセット付き）。
   - 右ペインに **NABI X-Ray ライブ診断**（BOS / SET / RESET 注意重み・監視デッドレーン発火数・発火スキル）をリアルタイム表示し、発火スキルを Tab 3 の回路マップ上へ連動ハイライト。

### 表示・UI 機能
- **右上歯車ボタン → `表示・テーマ設定` パネル**: Dark / Light テーマ切替（全 GPU プロット・DAG・回路マップ連動）、UI スケール（`85%〜130%` + `100%` リセット）、コード文字サイズ（`10.5〜16.0`）、下部ステータスバー表示 ON/OFF。
- **レスポンシブ設計**: 最小サイズ `720×520` まで崩れずフィット（狭幅時は縦スタックへ自動切替）。Windows / macOS / Linux の日本語システムフォント自動検出対応。

---

## 2. 起動・テスト手順

### 89M モデルを使う場合の事前準備（任意）
Tab 3 / Tab 4 で 89M モデルを使う場合は、GitHub Releases（[`models-v0.1.0`](https://github.com/Cerune-Lang/Nerune/releases/tag/models-v0.1.0)）から取得した `.zip` を `artifacts/models/<モデル名>/` へ展開しておくと自動認識されます。

### ビルド＆起動（Windows PowerShell / macOS / Linux）

```powershell
# リリースビルド＆起動
cargo run --release --manifest-path tools/nerune_studio/Cargo.toml
```

### ヘッドレス単体テスト（プリセット往復・T67 リンカ・日本語 UTF-8 チャット往復）

```powershell
cargo test --manifest-path tools/nerune_studio/Cargo.toml
```
