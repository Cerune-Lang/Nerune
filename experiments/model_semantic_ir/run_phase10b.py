"""Runner for Phase 10b (Issue #2): Randomized Differential Testing, Causal Intervention Fuzzing,
and Minimal Counterexample Shrinking. Generates frozen `observations_phase10b.json`."""

from __future__ import annotations

import json
import os
from pathlib import Path

from phase10b_random_differential import (
    run_random_causal_intervention_fuzz,
    run_random_differential_tests,
    shrink_operation_sequence,
)


def _find_rust_cli() -> Path | None:
    repo = Path(__file__).resolve().parent.parent.parent
    exe = "nerune-neir.exe" if os.name == "nt" else "nerune-neir"
    for profile in ("release", "debug"):
        cand = repo / "experiments" / "bidirectional_compiler" / "target" / profile / exe
        if cand.exists():
            return cand
    return None


def run_phase10b() -> dict:
    rust_cli = _find_rust_cli()
    diff_res = run_random_differential_tests(num_trials=12, seed=20261010, rust_cli_bin=rust_cli)
    causal_res = run_random_causal_intervention_fuzz(num_trials=20, seed=20261011)

    # Verify counterexample shrinker reduces a 7-op failing trace to its minimal 2-op witness
    trace = [
        {"op": "noop", "id": 0},
        {"op": "scale_slope", "id": 1},
        {"op": "noop", "id": 2},
        {"op": "exhaust_dead_lane", "id": 3},
        {"op": "noop", "id": 4},
        {"op": "exhaust_dead_lane", "id": 5},
        {"op": "verify", "id": 6},
    ]
    shrunk = shrink_operation_sequence(
        trace, lambda seq: sum(1 for x in seq if x["op"] == "exhaust_dead_lane") >= 2
    )
    return {
        "schema": "nerune-phase10b-observations-v1",
        "phase": "10b_issue2_random_differential_and_causal_fuzzing",
        "random_differential_neir_v2": diff_res,
        "random_causal_intervention_and_gauge": causal_res,
        "counterexample_shrinker_check": {
            "initial_len": len(trace),
            "shrunk_len": len(shrunk),
            "shrunk_ops": shrunk,
            "minimized_exact": len(shrunk) == 2,
        },
    }


def main() -> None:
    obs = run_phase10b()
    out_path = Path(__file__).resolve().parent / "observations_phase10b.json"
    out_path.write_text(json.dumps(obs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(obs, indent=2))


if __name__ == "__main__":
    main()
