# Nerune Studio（`nerune-studio`）

[Nerune ドキュメント案内](../../docs/README.md) | [接続規約・スキル結合仕様書](../../docs/specs/nabi-ani-specification.ja.md) | [ルート README](../../README.md)

**Rust（`egui` / `eframe` 0.31）** による、**Nerune（ネルネ）** 向けクロスプラットフォーム ネイティブデスクトップ IDE 兼可視化ビューワーです（Windows / macOS / Linux 対応・Node.js 不要）。

GUI・双方向コンパイラ（`nerune-bidir-exp`）・非干渉リンカ・89M バンドルの SHA-256 独立監査は Rust プロセス内で完結します。なお、**Tab 4 の 89M 対話推論のみ現時点ではローカルの Python/NumPy ワーカー（`nerune_chat_ui.py` 経由）をサブプロセス起動**して実行します。

---

## 1. 4 つの統合ワークスペース

1. **ソース ⇄ 3 階層 IR ⇄ ニューラルネットワーク IDE**
   - Cerune（セルーン）の `.ceru` ソース（または規則層 `.arir` / 回路層 `.ciir`）をライブ編集し、`Ctrl+Enter` で 3 階層 IR（規則 → 回路 → 演算グラフ）への変換と数値等価検証（`<= 1e-12`）を即時実行。
   - **自動フィット演算グラフ（DAG）**、**2D 決定面 & 超平面境界（マウスプローブ付き）**、**重みヒートマップ（未使用の予備ユニット識別付き）**、および **逆抽出 `.ceru` コード** を 1 画面で同時表示。
2. **モジュール静的リンカ（解析的非干渉検証）**
   - 2 つの回路モジュールを「解析的非干渉（$\ell_1$-Farkas 証明必須）」「重なり拒否」「線形合成許可」の各ポリシーで対話的に結合検証し、合成後の 2D 決定面を可視化。
3. **89M 12 層回路マップ & SHA-256 監査**
   - `artifacts/models/` 配下の展開済み 89M モデルバンドルを自動検出し、全 12 層の追加 Attention ヘッド（状態監視・時刻制御・状態保持）と追加 FFN ユニット枠・層間スキル配線を可視化。
   - ワンクリックで **Pure Rust SHA-256 独立監査**を実行可能。
4. **ローカル対話 & 内部状態リアルタイム診断**
   - 89M モデルとの対話（単発 / マルチターン履歴切替、検証用プリセットボタン付き）。
   - 右ペインに **状態保持ヘッドの注意重み（待機 / 保持 / ターン解除）・監視ユニット発火数・発火スキル** をリアルタイム表示し、発火スキルを Tab 3 の回路マップ上へ連動ハイライト。

### 表示・UI 機能
- **右上歯車ボタン → `表示・テーマ設定` パネル**: Dark / Light テーマ切替（全プロット・DAG・回路マップ連動）、UI スケール（`85%〜130%` + `100%` リセット）、コード文字サイズ（`10.5〜16.0`）、下部ステータスバー表示 ON/OFF。
- **レスポンシブ設計**: 最小サイズ `720×520` まで崩れずフィット（狭幅時は縦スタックへ自動切替）。Windows / macOS / Linux の日本語システムフォント自動検出対応。

---

## 2. 起動・テスト手順

### 89M モデルを使う場合の事前準備（任意）
Tab 3 / Tab 4 で 89M モデルを使う場合は、GitHub Releases（[`models-v0.1.0`](https://github.com/Cerune-Lang/Nerune/releases/tag/models-v0.1.0)）から取得した `.zip` を `artifacts/models/<モデル名>/` へ展開しておくと自動認識されます。

### ビルド＆起動（Windows PowerShell / macOS / Linux）

```powershell
cargo run --release --manifest-path tools/nerune_studio/Cargo.toml
```

### ヘッドレス単体テスト（プリセット往復・非干渉リンク・日本語 UTF-8 対話往復）

```powershell
cargo test --manifest-path tools/nerune_studio/Cargo.toml
```
