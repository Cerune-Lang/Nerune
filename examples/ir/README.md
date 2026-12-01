# Nerune 3 階層テキスト IR 代表例（Issue #4）

本ディレクトリには、Nerune IR の 3 つの意味階層（S2 / S1 / S0）それぞれの専用テキスト構文による小規模な代表例を格納しています。

| 意味階層 | IR 名称 | ファイル | 役割 |
| --- | --- | --- | --- |
| **S2** | Algorithmic IR（`.arir`） | [rule_high_x0.arir](rule_high_x0.arir) | 高位規則・入力定義域・保証レベル |
| **S1** | Circuit IR（`.ciir`） | [rule_high_x0.ciir](rule_high_x0.ciir) / [rule_low_x0.ciir](rule_low_x0.ciir) | 再配置可能ニューラルオブジェクト（正規化超平面・スロット要求） |
| **S0** | Operational IR（`.opir`） | [rule_high_x0.opir](rule_high_x0.opir) | 静的形状 Tensor DAG・`f64` リダクション順序・メモリ予算 |

## 検証・変換コマンド例

```sh
# 1. 各階層 IR の自動判別検査（S2 / S1 / S0）
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- \
  inspect-ir examples/ir/rule_high_x0.arir

# 2. 3 階層の意味等価性（S2 == S1 == S0）および S0 メモリ予算の一括検証
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- \
  verify-tiers \
  --arir examples/ir/rule_high_x0.arir \
  --ciir examples/ir/rule_high_x0.ciir \
  --opir examples/ir/rule_high_x0.opir

# 3. S2 (.arir) -> S1 (.ciir) -> S0 (.opir) の段階的ローワリング
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- \
  emit-ciir --input examples/ir/rule_high_x0.arir --out /tmp/out.ciir
cargo run --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir -- \
  emit-opir --input /tmp/out.ciir --reserved-dead 1 --memory-budget 1024 --out /tmp/out.opir
```
