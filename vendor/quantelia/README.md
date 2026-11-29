# Quantelia 暫定ベンダー同期ディレクトリ（CPS 導入後に削除予定）

このディレクトリは、Cerune のパッケージ／依存管理基盤（**Cerune Project System: CPS**, [Cerune Issue #338](https://github.com/Cerune-Lang/Cerune/issues/338)）が利用可能になるまでの**暫定ミラー**です。

- **上流リポジトリ**: `https://github.com/Cerune-Lang/Quantelia`
- **固定コミット・各ファイル SHA-256**: [SYNC_ORIGIN.json](SYNC_ORIGIN.json)
- **直接編集の禁止**: このディレクトリ内の `.ceru` ファイルを Nerune 側で直接書き換えないでください。変更が必要な場合は必ず上流の Quantelia を更新し、以下のコマンドで再同期します（CI が `scripts/sync_quantelia.py --check` で直接改変を検知します）。

```sh
python scripts/sync_quantelia.py --sync ../Quantelia
python scripts/sync_quantelia.py --check
```

---

## Cerune CPS 導入時の移行・削除手順（不要物を残さないための手順）

Cerune でローカル依存／固定 Git 依存（`Cerune.toml` + `Cerune.lock`）が使えるようになったら、以下の手順で**このディレクトリと同期スクリプトを完全に撤去**してください。

1. `Cerune.toml` の依存定義へ Quantelia（`https://github.com/Cerune-Lang/Quantelia`、`SYNC_ORIGIN.json` 記載のコミット以降）を追加する。
2. Nerune 内の `import` 箇所（`vendor/quantelia/*.ceru` を参照している行）を CPS の公開パッケージ `import` 構文へ置換する（対象確認コマンド: `git grep "vendor/quantelia"`）。
3. 以下の暫定ファイル群を完全に削除する。
   - `vendor/quantelia/` ディレクトリ全体（`*.ceru`, `SYNC_ORIGIN.json`, この `README.md`）
   - `scripts/sync_quantelia.py`
4. `.github/workflows/ci.yml` から `scripts/sync_quantelia.py --check` のステップを削除し、CPS の `cerune project check` / 多経路テストへ切り替える。
5. 全テスト・4 経路実行一致を再確認する。
