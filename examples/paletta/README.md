# Paletta 6-Route Cryptographic Verification (`examples/paletta/`)

This directory contains self-contained, zero-import Cerune witness programs verified and cryptographically replayed across all **6 Cerune execution routes** (`hir`, `mir`, `ssa`, `vm`, `saved-ir`, `saved-vm`) using unmodified [Paletta](https://github.com/Cerune-Lang/Paletta) (`paletta-record-v2`), plus a Luve-compatible read-only evidence summary (`evidence_summary.json`).

## Verified 6-Route Witness Cases

| Case | Directory | What It Verifies | Source Bytes | `source_sha256` | `plan_sha256` | Status |
| --- | --- | --- | ---: | --- | --- | --- |
| `nerune-diff-verify` | `examples/paletta/` | `D1`–`D6`: `L=3` nested ReLU parity, Coupled Diff-IBP vs Naive IBP wrapping, continuous dead-lane zero leakage, VeryDiff Margin Top-1, Theorem T8 CE3 rounding rejection, OPEN-5 hidden-symmetry witness pair | 3,378 | `7a58bc2dd0224582eb8923748a4a2fe902e5487077585500d0f5288c79b76816` | `7841b662fda14ca621efdefbf90337976981b2d70d0a364be12a4fb851d2c32b` | `6/6 matched`, `agreement: true`, `passed: true` |
| `nerune-simplify-ce` | `examples/paletta/simplify_ce/` | `S1`–`S6`: Live 14B `T5` `141p ≡ 22p` depth-2→1 collapse, `T101`–`T103` starter `9p ≡ 7p` & exact zero cancellation, `CE23` cancelled-knot perturbation, `CE24` BOS norm-spike misfire vs bias-free homogeneous gate, `CE25` elastic-depth looped aliasing (`r=1..4` vs `r=5,6`), Telgarsky depth-2 witness | 2,907 | `75ba8bd13c644f2f5b0d56e35b1ebf49ca3d949f8e9a41173f2a51ba71301dca` | `a7a77218dde674d90cc00c22ffde642039784d292c3702dd32766734c1b73151` | `6/6 matched`, `agreement: true`, `passed: true` |

Because Paletta isolates each case with strict capability bounds (`Cerune.permissions.toml` fixed filename allowlist `plan.json`, `program.ceru`, `program.record.json`; `"images": true` source cap 16 KiB, saved image cap 128 KiB, zero `import` substring even in comments), each case lives in its own directory and uses `.gitattributes` (`eol=lf`) to guarantee byte-identical SHA-256 hashes on Windows and Linux.

## Luve-Compatible Read-Only Evidence Bundle (`evidence_summary.json`)

[`evidence_summary.json`](evidence_summary.json) (`schema: "nerune-paletta-luve-evidence-v1"`) binds both 6-route Paletta records, the Lean 4 `136/136` formal audit, the 5-family counterexample taxonomy (`26` CEs), and frozen M3/M4 experiment digests into Luve `luve-evidence`-style fixed read-only summary pages (`cerune://evidence/nerune/...`). See [`docs/specs/nerune-paletta-luve-evidence.ja.md`](../../docs/specs/nerune-paletta-luve-evidence.ja.md).

## Reproducing with Unmodified Paletta

1. Generate a fresh `process.json` using Paletta's `configure` command (`output_bytes: 135168`, required for `saved-ir` / `saved-vm` builds):

```powershell
cerune project run configure `
  --manifest <PALETTA_DIR>\Cerune.toml `
  --allow-read <PALETTA_DIR> `
  --route vm `
  --permissions-sha256 b72d5af0dc002244b0ccc4669ecf070c690d8fe90e9cd2b3a8287b89b9879c40 `
  --file-root <CFG_DIR> `
  -- windows <CERUNE_EXE> <CFG_DIR>\empty
```

2. Run `verify` and `replay` on both cases:

```powershell
# Case 1: Differential verification witness
cerune project run paletta `
  --manifest <PALETTA_DIR>\Cerune.toml --allow-read <PALETTA_DIR> --route vm `
  --permissions-sha256 b72d5af0dc002244b0ccc4669ecf070c690d8fe90e9cd2b3a8287b89b9879c40 `
  --file-root <NERUNE_DIR>\examples\paletta --process-config <CFG_DIR>\process.json `
  -- replay plan.json nerune-diff-verify program.record.json

# Case 2: M1-M2 Semantic-IR simplification & counterexamples witness
cerune project run paletta `
  --manifest <PALETTA_DIR>\Cerune.toml --allow-read <PALETTA_DIR> --route vm `
  --permissions-sha256 b72d5af0dc002244b0ccc4669ecf070c690d8fe90e9cd2b3a8287b89b9879c40 `
  --file-root <NERUNE_DIR>\examples\paletta\simplify_ce --process-config <CFG_DIR>\process.json `
  -- replay plan.json nerune-simplify-ce program.record.json
```

3. Regenerate & audit the Luve-compatible evidence summary:

```powershell
python experiments/model_semantic_ir/build_luve_evidence_bundle.py
python -m unittest experiments/model_semantic_ir/test_paletta_luve_evidence.py -v
```

Both `examples/paletta/program.ceru` and `examples/paletta/simplify_ce/program.ceru` are also verified across all 4 routes in Nerune's GitHub Actions CI (`scripts/verify_ci.py --cerune <cerune_bin>`).
