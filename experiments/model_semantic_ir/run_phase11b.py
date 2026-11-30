"""Run Phase 11b: Tokenizer Semantics & Randomized Property/Differential Verification Harness.
Generates frozen `observations_phase11b.json`."""

from __future__ import annotations

import json
from pathlib import Path

from phase11b_tokenizer_differential import run_randomized_tokenizer_pbt


def main() -> None:
    obs = run_randomized_tokenizer_pbt(
        num_strings=200,
        num_fuzz_invalid=60,
        merge_counts=(0, 8, 32, 64),
        seed=11021,
    )
    out_path = Path(__file__).resolve().parent / "observations_phase11b.json"
    out_path.write_text(json.dumps(obs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(
        f"Verified {obs['total_roundtrips_verified']} round-trips, "
        f"rejected {obs['total_invalid_utf8_rejected']} fuzzed invalid UTF-8 cases & "
        f"{obs['total_invalid_tokens_rejected']} invalid token sequences."
    )


if __name__ == "__main__":
    main()
