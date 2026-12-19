# Real-LLM Verified-iWSP CEGIS Benchmark: Continuous Differential Verification vs. Sparse Finite-Grid Feedback (98-Trial A/B Audit: `4B / 7B / 14B`)

[日本語](verified-iwsp-real-llm-cegis.ja.md) | English

[Docs Index](../README.md) | [Bidirectional Compiler Article](model-semantic-ir-bidirectional-verification.en.md) | [Research Overview](../research-overview.ja.md) | [Colab T4 Notebook](../../colab/nerune_verified_iwsp_colab.ipynb) | [Bidirectional Compiler README](../../experiments/bidirectional_compiler/README.md) | [Python Experiments README](../../experiments/model_semantic_ir/README.md)

---

## Executive Summary

We empirically evaluated **Verified-iWSP**, upgrading the iterative weight-space programming loop of [iWSP (Mehta et al., 2026, arXiv:2611.18114)](../../REFERENCES.md) from LLM-auditing and finite-point checks to a **continuous-domain CEGIS loop** backed by exact loop unrolling (`LoopedModel::unroll_relu_to_deep_mlp`, T86 skip-pair encoding) and `DifferentialZonotope` (SISM + Branch-and-Bound).

Using live GPU LLMs (`gemma3:4b` and `qwen2.5-coder:7b` locally on RTX 3070 8 GB, plus **`qwen2.5-coder:14b` on Google Colab Pro T4 16 GB** over OpenAI-compatible `/v1/chat/completions`) across 7 zero-leakage tasks, we ran a 4-stage controlled ablation totaling **98 completed trials** (plus 2 preserved `llama3.2:latest` timeout records and 6 partial Colab T4 `7B` CoT records):

- **Zero `CE22` false passes**: Sparse finite-grid feedback (`finite_grid_scalar`, `grid_n = 3`) suffered a **70.0% false-pass rate among accepted programs (7/10; every `T5` trial passed Turn 0 with `grid_err = 0.0` despite true continuous error `0.5`)**, whereas Nerune continuous CEGIS produced **0/6 false passes (0.0%)** with all 6 accepted programs certifying `max_diff_ub = 0.0` and matching identically across all 4 Cerune compiler routes.
- **`0.450%` verifier overhead (`0.028%` on Linux Colab `14B`)**: Across all 49 continuous CEGIS trials, the Rust CLI [`nerune-neir verified-iwsp`](../../experiments/bidirectional_compiler/src/bin/nerune_neir.rs) spent **6.548 s total** vs. **1,455.07 s** of LLM inference (`0.094 s / 333.12 s` on Colab T4 `14B` — **3,544× faster** than the LLM).
- **100% `F2` unbounded-loop self-repair**: All three models (`4B / 7B / 14B`) repaired `T7`'s unbounded `while h > 0.0` loop into a statically bounded `while t < 4` loop in **14/14 trials** (7/7 CEGIS, 7/7 Grid).
- **`7B -> 14B` scaling (code-only `witness_bundle` parity)**: Scaling to `qwen2.5-coder:14b` on Colab T4 eliminated all Cerune syntax errors (**`6 -> 0`** across 14 trials) and doubled sound passes without CoT (**`2/7`: `T1` in 1 turn, `T4` in 3 turns**, vs. `7B` `1/7` and `14B` `finite_grid_scalar` `0/7` with `100%` false pass).
- **Honest limits**: Even at `14B`, text-only reasoning without a numeric/symbolic solver did not converge within 6 turns on 4–5 coupled continuous constants (`T2`, `T3`) or 4-step recurrent exponent arithmetic (`1.25^4`, `0.75^4` in `T6`, `T7`), and on `T5` `14B` expanded the hat bump into a 10-term alternating cancellation series (`params = 141`) instead of returning `0.0`.

---

## 1. Setup & Wire-Protocol Transparency

- **Hardware**: `NVIDIA GeForce RTX 3070` (`8192 MiB` VRAM, `5901–6699 MiB` free during runs).
- **Backend distinction**: Because `torch`/`transformers` are absent from the local venv and no cloud API keys are set, live runs hit the local **Ollama OpenAI-compatible `/v1/chat/completions`** server (`http://127.0.0.1:11434/v1`). [`run_verified_iwsp_real_llm.py`](../../experiments/model_semantic_ir/run_verified_iwsp_real_llm.py) uses pure stdlib `urllib.request` with the **identical HTTP wire contract** as [`nerune_openai_server.py`](../../experiments/model_semantic_ir/nerune_openai_server.py) (verified offline in [`test_verified_iwsp_real_llm.py`](../../experiments/model_semantic_ir/test_verified_iwsp_real_llm.py)). Live measurements here reflect Ollama quantized weights, not an overlay-patched 7B checkpoint via `nerune_openai_server.py`.
- **Unedited failure handling**: On this host, `qwen3.5:4b` and `qwen2.5:7b-instruct` returned HTTP 404 from Ollama, while `llama3.2:latest` hung with `TimeoutError` after model swap from `gemma3:4b` (2 `api_error` records retained verbatim in Run 1's JSON).

---

## 2. Four-Stage Results (98 Completed Trials)

Frozen unedited logs:
- Run 1 (single witness, code-only, RTX 3070): [`observations_verified_iwsp_real_llm_v1_single_witness.json`](../../experiments/model_semantic_ir/observations_verified_iwsp_real_llm_v1_single_witness.json)
- Run 2 (`witness_bundle`, code-only + `relu` snippet, RTX 3070): [`observations_verified_iwsp_real_llm_v2_multi_witness.json`](../../experiments/model_semantic_ir/observations_verified_iwsp_real_llm_v2_multi_witness.json)
- Run 3 (`witness_bundle` + `--allow-cot`, RTX 3070): [`observations_verified_iwsp_real_llm_v3_cot.json`](../../experiments/model_semantic_ir/observations_verified_iwsp_real_llm_v3_cot.json)
- Run 4 (Colab Pro T4 16 GB, `qwen2.5-coder:14b` code-only, 14 completed trials): `/content/nerune_verified_iwsp_out/observations_verified_iwsp_colab_14b_v2.json` (`326 KB`, `sha256:506d81a45eb0a3141a3f49ead744323e4697b07a45788ed21203ab1ccf867903`; plus partial `7B` CoT `observations_verified_iwsp_colab_7b_cot_partial.json`, `sha256:5bf2146cfee6afa83d421c4eed45d8392ffb96d1939ba700ebef44ee8cd16759`, 6 trials, `955.75 s` LLM vs `0.102 s` verifier). Because the browser webview download did not expose a local filesystem path, only terminal-verified hashes, metrics, and verbatim code excerpts are recorded in Git.

| Aggregate (`gemma3:4b` + `qwen2.5-coder:7b` + `qwen2.5-coder:14b`) | Nerune Continuous CEGIS | Sparse Finite-Grid (`grid_n = 3`) |
| --- | ---: | ---: |
| Completed trials | 49 | 49 |
| Arm accepted / soundly verified | 6 / **6** | 10 / 3 |
| False passes / false-pass rate (of accepted) | **0 / 0.0%** | **7 / 70.0%** |
| `F2` unbounded-loop self-repairs | **7/7 (100%)** | **7/7 (100%)** |
| Total LLM inference time | 1,455.07 s | 1,192.26 s |
| Total Rust verifier time (% of LLM) | **6.548 s (`0.450%`)** | 5.104 s (`0.428%`) |

All five unique real-LLM synthesized/repaired programs that certified `max_diff_ub = 0.0` (local `7B` `T1`/`T4`, local `4B` `T1`, and Colab T4 `14B` `T1`/`T4`) produced byte-identical stdout across all four Cerune routes (`run`, `run-mir`, `run-mir --ssa`, `run-vm`).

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
