# Paletta 6-Route Cryptographic Verification (`examples/paletta/`)

This directory contains a self-contained Cerune differential-verification witness program (`program.ceru`), its Paletta verification plan (`plan.json`), and the frozen 6-route cryptographic record (`program.record.json`, schema `paletta-record-v2`).

## What `program.ceru` Verifies

`program.ceru` implements scalar-unrolled, zero-import Cerune checks for:

1. **Differential IBP vs Naive Independent IBP** on an identical 2-unit ReLU model over `[-1, 1]^2` (naive IBP over-approximates to `> 0`, while coupled Differential IBP proves exact `0.0` upper bound).
2. **Theorem T8 IEEE-754 `f64` Dead-Certification Margin** rejecting the `5.0e-17` round-to-nearest absorption counterexample (CE3) where `-1.0 + 5e-17 == -1.0`.
3. **VeryDiff Margin-Certified Top-1 Equivalence** (TACAS 2025): `min_margin = 3.2 > 2 * eps_diff = 0.04` implies Top-1 classification preservation across the entire continuous input box.
4. **Scale-Invariant Symbol Matching (SISM)** positive homogeneity identity on a rescaled ReLU pair (`s = 2.5`) with exact `0.0` residual.

Because Paletta isolates each case with strict capability bounds and tests serialized `saved-ir` and `saved-vm` images, `program.ceru` is written without `import` declarations or large array literals so it compiles well under Cerune's 128 KiB image limit (`build ir` ≈ 38 KiB, `build vm` ≈ 46 KiB).

## Verified 6-Route Record (`paletta-record-v2`)

| Field | Value |
| --- | --- |
| Case | `nerune-diff-verify` |
| `source_sha256` | `7a58bc2dd0224582eb8923748a4a2fe902e5487077585500d0f5288c79b76816` |
| `plan_sha256` | `7841b662fda14ca621efdefbf90337976981b2d70d0a364be12a4fb851d2c32b` |
| Routes Verified | `hir`, `mir`, `ssa`, `vm`, `saved-ir`, `saved-vm` (all `63` stdout bytes, `exit: 0`, `status: "matched"`) |
| `agreement` / `passed` | `true` / `true` (both `verify` and `replay`) |

## Reproducing with Paletta

Generate a fresh `process.json` via Paletta's `configure` command (requires a workspace copy of [Cerune](https://github.com/Cerune-Lang/Cerune) and [Paletta](https://github.com/Cerune-Lang/Paletta)), then run `verify` and `replay`:

```powershell
# 1. Verify all 6 routes (hir, mir, ssa, vm, saved-ir, saved-vm) and write record
cerune project run paletta `
  --manifest <PALETTA_DIR>\Cerune.toml `
  --allow-read <PALETTA_DIR> `
  --route vm `
  --permissions-sha256 b72d5af0dc002244b0ccc4669ecf070c690d8fe90e9cd2b3a8287b89b9879c40 `
  --file-root <NERUNE_DIR>\examples\paletta `
  --process-config <PROCESS_JSON> `
  -- verify plan.json nerune-diff-verify program.record.json

# 2. Cryptographic replay check against the frozen record
cerune project run paletta `
  --manifest <PALETTA_DIR>\Cerune.toml `
  --allow-read <PALETTA_DIR> `
  --route vm `
  --permissions-sha256 b72d5af0dc002244b0ccc4669ecf070c690d8fe90e9cd2b3a8287b89b9879c40 `
  --file-root <NERUNE_DIR>\examples\paletta `
  --process-config <PROCESS_JSON> `
  -- replay plan.json nerune-diff-verify program.record.json
```

`examples/paletta/program.ceru` is also included in Nerune's standard 4-route CI check (`scripts/verify_ci.py --cerune <cerune_bin>`).
