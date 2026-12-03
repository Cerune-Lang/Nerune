# Nerune Studio (`nerune-studio`)

Pure Rust (`egui` / `eframe`) cross-platform native desktop IDE & visualizer for **Nerune** (Windows / macOS / Linux).

Links `nerune-bidir-exp` directly in-process (zero subprocess latency for Source ⇄ IR ⇄ NN) and provides 4 integrated workspaces:

1. **Source ⇄ 3-Tier IR ⇄ NN IDE**: Edit Cerune `.ceru` (or S2 `.arir` / S1 `.ciir`) live, inspect `S2 .arir -> S1 .ciir -> S0 .opir` DAG + `verify-tiers` numerical equivalence (`<= 1e-12`), explore the 2D CPWL decision surface & hyperplane kink lines with live mouse probing, inspect the `ReLUMLP` weight heatmap (`W1, b1, W2, b2` + certified dead lanes), and inspect reverse decompilation (`NN -> IR -> .ceru`).
2. **Neural Linker (Theorem T67)**: Link two `.ciir` modules interactively under `RequireAnalyticDisjoint` (Theorem T67 analytic $\ell_1$-Farkas certificate), `RejectOverlap`, or `AllowAdditive`, with live 2D composite geometry.
3. **89M NABI Circuit Map**: Auto-discovers extracted `nerune-tiny-chat-bundle-v1` bundles in `artifacts/models/`, visualizes all 12 layers (`layer_n_heads` Watch/Clock/SR-Latch shards & `layer_d_ff` pools), highlights multi-layer skill dataflow wires (`L6/L7 -> L8 -> L9 -> L10 -> L11`), and runs pure-Rust SHA-256 + NABI invariant audits (`verify_tiny_chat_bundle_dir`).
4. **Chat & Live X-Ray**: Interactive chat with local 89M bundles showing live Latch head attention weights & fired skills, automatically highlighting fired skills back on the NABI Circuit Map.

## Launch (Windows / macOS / Linux)

```powershell
cargo run --release --manifest-path tools\nerune_studio\Cargo.toml
```

## Headless Unit Tests

```powershell
cargo test --manifest-path tools\nerune_studio\Cargo.toml
```
