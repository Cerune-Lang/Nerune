# Nerune × Paletta × Luve 読み取り専用検証証拠仕様（`nerune-paletta-luve-evidence-v1`）

[ドキュメント案内](../README.md) | [Paletta 6 経路検証 README](../../examples/paletta/README.md) | [研究ロードマップ](bidirectional-compiler-research-roadmap.ja.md)

---

## 1. 目的と責務境界

本仕様は、Nerune の双方向コンパイラ検証成果物（Cerune 6 経路暗号検証記録・Lean 4 公理監査・反例 5 ファミリー分類・SISM/CEGIS 実測観測バンドル）を、[Paletta](https://github.com/Cerune-Lang/Paletta) の厳格な 6 経路検証契約および [Luve](https://github.com/Cerune-Lang/Luve)（`luve-check` / `luve-evidence`）の読み取り専用 MCP 証拠公開原則に沿って統合するためのデータ契約と再現手順を定めます。

- **Paletta の責務**: 単一ファイル・`import` 禁止・メモリ/出力/時間上限付き隔離環境で、Cerune ソースを 6 経路（`hir`, `mir`, `ssa`, `vm`, `saved-ir`, `saved-vm`）で実行・保存・再現し、`paletta-record-v2`（`plan_sha256`, `source_sha256`, `compiler_sha256`, `agreement`, `passed`）を発行する。
- **Luve の責務**: `luve-evidence`（`src/luve-evidence.ceru`）の設計原則に従い、生の実行ファイルパスや任意ファイルの書き換え権限を外部クライアントへ公開せず、**検証済み定型要約ページ（`cerune://evidence/nerune/...`）のみを読み取り専用で提示**する。生の記録と SHA-256 ダイジェストは手元に残し、独立再検証を可能にする。
- **Nerune の責務**: 検証対象の自己完結 Cerune 証人（`examples/paletta/`・`examples/paletta/simplify_ce/`）、Lean 4 監査結果（136 宣言）、および凍結観測バンドル（M3・M4）の SHA-256 整合性を [build_luve_evidence_bundle.py](../../experiments/model_semantic_ir/build_luve_evidence_bundle.py) で束ね、[evidence_summary.json](../../examples/paletta/evidence_summary.json) を生成・監査する。

> **重要（外部リポジトリ非改変）**: 本仕様は Paletta 既存の固定許可セット（`Cerune.permissions.toml` の `file-read` / `file-create` にある `plan.json`, `program.ceru`, `program.record.json`、および固定ピン `b72d5af0dc002244b0ccc4669ecf070c690d8fe90e9cd2b3a8287b89b9879c40`）をそのまま利用できるよう、ケースごとに専用ディレクトリ（`examples/paletta/` と `examples/paletta/simplify_ce/`）へ分離しています。Paletta・Luve 本体への改変は一切不要です。

---

## 2. 収録する Paletta 6 経路証人ケース

| ケース名 | ディレクトリ | 検証対象（6 経路 `hir/mir/ssa/vm/saved-ir/saved-vm`） | バイト数 |
| --- | --- | --- | --- |
| `nerune-diff-verify` | `examples/paletta/` | `L=3` 入れ子 ReLU 往復、Coupled Diff-IBP vs Naive IBP、不変領域ゼロ漏洩、VeryDiff Margin Top-1、T8 CE3 丸め反例、OPEN-5 隠れ対称性証人ペア（`D1`–`D6`） | 3,378 B |
| `nerune-simplify-ce` | `examples/paletta/simplify_ce/` | 実測 14B `T5` `141p ≡ 22p` 深さ縮約、`T101`–`T103` スターター縮約＆厳密ゼロ相殺、`CE23` 相殺キンク摂動、`CE24` ノルムスパイク誤発火 vs 斉次ゲート、`CE25` 弾性深さループエイリアシング（`r=1..4` vs `r=5,6`）、Telgarsky 深さ 2 証人（`S1`–`S6`） | 2,907 B |

両ケースとも `examples/paletta/.gitattributes` により `*.ceru` / `*.json` を LF 固定とし、Windows・Linux 間でバイト厳密な SHA-256 一致を保証します。また両 `program.ceru` は Nerune の 4 経路 CI（`scripts/verify_ci.py --cerune <bin>`）でも自動照合されます。

---

## 3. Luve 読み取り専用公開フォーマット（`evidence_summary.json`）

`nerune-paletta-luve-evidence-v1` は以下を保持します。

1. `paletta_6route_cases`: 各 Paletta ケースの `plan_sha256`, `source_sha256`, `record_sha256`, `compiler_sha256`, 6 経路合否、`luve_mcp_uri`, `luve_fixed_summary`。
2. `lean4_formal_audit`: `observations_formal_v0.json` と `counterexample_taxonomy.json` の SHA-256、ツールチェーン（`leanprover/lean4:v4.36.0`）、監査宣言数（136）、反例数（26 / 5 ファミリー）、公理クリーン判定。
3. `frozen_experiment_digests`: M3（120 試行：ローカル 80 + Colab 14B 40）および M4（異種モデル間 S2 移植＆`CE24` 監査）凍結観測 JSON の SHA-256。
4. `luve_readonly_pages`: Luve の `guides::Page`（`uri`, `name`, `lang`, `body`）と同型の固定要約リスト（`cerune://evidence/nerune/nerune-diff-verify`, `cerune://evidence/nerune/nerune-simplify-ce`, `cerune://evidence/nerune/lean4-audit`）。

---

## 4. 再現・監査手順

```powershell
# 1. Paletta process.json の生成（Windows の例；出力上限 135168 B を含む最新 configure を使用）
cerune project run configure --manifest <PALETTA_DIR>\Cerune.toml --allow-read <PALETTA_DIR> `
  --route vm --permissions-sha256 b72d5af0dc002244b0ccc4669ecf070c690d8fe90e9cd2b3a8287b89b9879c40 `
  --file-root <CFG_DIR> -- windows <CERUNE_EXE> <CFG_DIR>\empty

# 2. M1-M2 証人の 6 経路検証と暗号リプレイ
cerune project run paletta --manifest <PALETTA_DIR>\Cerune.toml --allow-read <PALETTA_DIR> `
  --route vm --permissions-sha256 b72d5af0dc002244b0ccc4669ecf070c690d8fe90e9cd2b3a8287b89b9879c40 `
  --file-root examples\paletta\simplify_ce --process-config <CFG_DIR>\process.json `
  -- verify plan.json nerune-simplify-ce program.record.json

cerune project run paletta --manifest <PALETTA_DIR>\Cerune.toml --allow-read <PALETTA_DIR> `
  --route vm --permissions-sha256 b72d5af0dc002244b0ccc4669ecf070c690d8fe90e9cd2b3a8287b89b9879c40 `
  --file-root examples\paletta\simplify_ce --process-config <CFG_DIR>\process.json `
  -- replay plan.json nerune-simplify-ce program.record.json

# 3. Luve 互換証拠要約の再生成と自動テスト
python experiments/model_semantic_ir/build_luve_evidence_bundle.py
python -m unittest experiments/model_semantic_ir/test_paletta_luve_evidence.py -v
```
