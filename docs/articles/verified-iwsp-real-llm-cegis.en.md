# Real-LLM Verified-iWSP CEGIS Benchmark: Continuous Differential Verification vs. Sparse Finite-Grid Feedback (84-Trial A/B Audit)

[日本語](verified-iwsp-real-llm-cegis.ja.md) | English

[Docs Index](../README.md) | [Bidirectional Compiler Article](model-semantic-ir-bidirectional-verification.en.md) | [Research Overview](../research-overview.ja.md) | [Bidirectional Compiler README](../../experiments/bidirectional_compiler/README.md) | [Python Experiments README](../../experiments/model_semantic_ir/README.md)

---

## Executive Summary

We empirically evaluated **Verified-iWSP**, upgrading the iterative weight-space programming loop of [iWSP (Mehta et al., 2026, arXiv:2611.18114)](../../REFERENCES.md) from LLM-auditing and finite-point checks to a **continuous-domain CEGIS loop** backed by exact loop unrolling (`LoopedModel::unroll_relu_to_deep_mlp`, T86 skip-pair encoding) and `DifferentialZonotope` (SISM + Branch-and-Bound).

Using live local GPU LLMs (`qwen2.5-coder:7b` and `gemma3:4b` over OpenAI-compatible `/v1/chat/completions`) across 7 zero-leakage tasks (deep/nested ReLU repair & synthesis, a `CE22` interior bump trap, bounded `while t < 4` Looped Transformer repair, and `F2` unbounded-loop rejection), we ran a 3-stage controlled ablation totaling **84 completed trials** (plus 2 preserved `llama3.2:latest` timeout records):

- **Zero `CE22` false passes**: Sparse finite-grid feedback (`finite_grid_scalar`, `grid_n = 3`) suffered a **66.7% false-pass rate among accepted programs (6/9; every single `T5` trial passed Turn 0 with `grid_err = 0.0` despite true continuous error `0.5`)**, whereas Nerune continuous CEGIS produced **0/4 false passes (0.0%)** and all 4 accepted programs certified `max_diff_ub = 0.0` and matched identically across all 4 Cerune compiler routes.
- **`0.575%` verifier overhead**: Across all 42 continuous CEGIS trials, the Rust CLI [`nerune-neir verified-iwsp`](../../experiments/bidirectional_compiler/src/bin/nerune_neir.rs) spent **6.454 s total** vs. **1,121.95 s** of LLM inference.
- **100% `F2` unbounded-loop self-repair**: Both models repaired `T7`'s unbounded `while h > 0.0` loop into a statically bounded `while t < 4` loop in **12/12 trials** (6/6 CEGIS, 6/6 Grid).
- **Single-witness identifiability stall & remedy**: Run 1's single-witness feedback returned only midpoint `x = [0.0]` on `T7`, trapping `qwen2.5-coder:7b` in a 1D binary search over `b0`. Adding a diverse `witness_bundle` in Run 2 cut `qwen2.5-coder:7b`'s `T1` turns from `3 -> 1` and shrunk `T5` error by **64×** (`0.5 -> 0.0078125`). Adding step-by-step algebra (Run 3, `--allow-cot`) enabled `qwen2.5-coder:7b` to solve `T4` in 3 turns and `gemma3:4b` to solve `T1` in 5 turns (`0/2` false passes), while `finite_grid_scalar + CoT` scored `0/7` sound passes on both models (`2/2` false passes).
- **Honest limits**: Without an external symbolic/numeric solver tool, 4B–7B models alone did not converge within 6 turns on 4–5 coupled continuous constants (`T2`, `T3`) or 4-step recurrent exponent arithmetic (`1.25^4`, `0.75^4` in `T6`, `T7`).

---

## 1. Setup & Wire-Protocol Transparency

- **Hardware**: `NVIDIA GeForce RTX 3070` (`8192 MiB` VRAM, `5901–6699 MiB` free during runs).
- **Backend distinction**: Because `torch`/`transformers` are absent from the local venv and no cloud API keys are set, live runs hit the local **Ollama OpenAI-compatible `/v1/chat/completions`** server (`http://127.0.0.1:11434/v1`). [`run_verified_iwsp_real_llm.py`](../../experiments/model_semantic_ir/run_verified_iwsp_real_llm.py) uses pure stdlib `urllib.request` with the **identical HTTP wire contract** as [`nerune_openai_server.py`](../../experiments/model_semantic_ir/nerune_openai_server.py) (verified offline in [`test_verified_iwsp_real_llm.py`](../../experiments/model_semantic_ir/test_verified_iwsp_real_llm.py)). Live measurements here reflect Ollama quantized weights, not an overlay-patched 7B checkpoint via `nerune_openai_server.py`.
- **Unedited failure handling**: On this host, `qwen3.5:4b` and `qwen2.5:7b-instruct` returned HTTP 404 from Ollama, while `llama3.2:latest` hung with `TimeoutError` after model swap from `gemma3:4b` (2 `api_error` records retained verbatim in Run 1's JSON).

---

## 2. Three-Stage Results (84 Completed Trials)

Frozen unedited logs:
- Run 1 (single witness, code-only): [`observations_verified_iwsp_real_llm_v1_single_witness.json`](../../experiments/model_semantic_ir/observations_verified_iwsp_real_llm_v1_single_witness.json)
- Run 2 (`witness_bundle`, code-only + `relu` snippet): [`observations_verified_iwsp_real_llm_v2_multi_witness.json`](../../experiments/model_semantic_ir/observations_verified_iwsp_real_llm_v2_multi_witness.json)
- Run 3 (`witness_bundle` + `--allow-cot`): [`observations_verified_iwsp_real_llm_v3_cot.json`](../../experiments/model_semantic_ir/observations_verified_iwsp_real_llm_v3_cot.json)

| Aggregate (`qwen2.5-coder:7b` + `gemma3:4b`) | Nerune Continuous CEGIS | Sparse Finite-Grid (`grid_n = 3`) |
| --- | ---: | ---: |
| Completed trials | 42 | 42 |
| Arm accepted / soundly verified | 4 / **4** | 9 / 3 |
| False passes / false-pass rate (of accepted) | **0 / 0.0%** | **6 / 66.7%** |
| `F2` unbounded-loop self-repairs | **6/6 (100%)** | **6/6 (100%)** |
| Total LLM inference time | 1,121.95 s | 913.83 s |
| Total Rust verifier time (% of LLM) | **6.454 s (`0.575%`)** | 4.997 s (`0.547%`) |

All three real-LLM synthesized/repaired programs that certified `max_diff_ub = 0.0` (`qwen2.5-coder:7b` `T1` in Run 2, `qwen2.5-coder:7b` `T4` in Run 3, and `gemma3:4b` `T1` in Run 3) produced byte-identical stdout across all four Cerune routes (`run`, `run-mir`, `run-mir --ssa`, `run-vm`).

### Key Failure Modes Observed
1. **Run 1 `T4` & Run 2 `T4` (Cerune syntax gap)**: Without explicit syntax templates, both models used Rust-style implicit returns or untyped `let theta = 0.5;`, failing syntax checks even when `qwen2.5-coder:7b` guessed exact `theta = 0.4` on Turn 2 of Run 1.
2. **Run 1 `T5` (`IrRepresentationLimit` anchoring)**: Refuted at `x = 0.5`, `qwen2.5-coder:7b` kept multiplying `(1.0 - relu(...))` terms onto the starter hat bump, triggering `IrRepresentationLimit` 6 times.
3. **Run 2 `T5` (error halving without exact simplification)**: `qwen2.5-coder:7b` halved the bump amplitude every turn (`0.5 -> 0.25 -> 0.125 -> 0.0625 -> 0.03125 -> 0.015625 -> 0.0078125`), a **64×** continuous reduction vs. `finite_grid_scalar`'s immediate Turn 0 false pass.
4. **Run 1 vs. Run 3 `T7`**: Single-witness midpoint feedback locked `qwen2.5-coder:7b` onto `x = [0.0]` (`b0: 0.1 -> 0.2 -> 0.15 -> ...`); Run 3's `witness_bundle` + CoT recovered both `while t < 4` **and** exact `b0 = 0.4` (missing only `alpha = 0.25`, stopping at `0.1`, `ub = 3.409`).
5. **CoT latency/syntax tradeoff**: `--allow-cot` raised LLM latency `4–9×`, increased `gemma3:4b` syntax errors (`6–7 -> 17–18`), and caused `max_tokens = 1536` truncation on `qwen2.5-coder:7b` `T5`.

---

## 3. Reproducibility

```powershell
cargo test --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --test looped_transformer_tests
cargo build --release --manifest-path experiments/bidirectional_compiler/Cargo.toml --bin nerune-neir
experiments/model_semantic_ir/.venv/Scripts/python.exe -m unittest -v experiments/model_semantic_ir/test_verified_iwsp_real_llm.py
experiments/model_semantic_ir/.venv/Scripts/python.exe experiments/model_semantic_ir/run_verified_iwsp_real_llm.py `
  --base-url http://127.0.0.1:11434/v1 `
  --models qwen2.5-coder:7b,gemma3:4b `
  --modes cegis_multi_witness,finite_grid_scalar `
  --allow-cot --max-turns 6 --temperature 0.0 --max-tokens 1536 `
  --out observations_verified_iwsp_repro.json
```
