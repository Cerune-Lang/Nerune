"""Sync or verify Nerune's temporary pre-CPS vendor mirror of Quantelia.

Temporary bridge until Cerune Project System (CPS, Cerune Issue #338) supports
declared local/Git package dependencies. See `vendor/quantelia/README.md` for
the exact removal and migration steps once CPS lands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR_DIR = ROOT / "vendor" / "quantelia"
ORIGIN_FILE = VENDOR_DIR / "SYNC_ORIGIN.json"

MIRRORED_FILES = [
    "shape.ceru",
    "tensor_f32.ceru",
    "tensor_f64.ceru",
    "linalg.ceru",
    "interval.ceru",
    "error_tier.ceru",
]


def normalized_sha256(path: Path) -> str:
    """Compute SHA-256 over LF-normalized UTF-8 bytes so Windows CRLF checkouts match Linux CI."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def do_sync(quantelia_root: Path) -> int:
    src_dir = quantelia_root / "src"
    if not src_dir.is_dir():
        print(f"FAIL: Quantelia src directory not found: {src_dir}", file=sys.stderr)
        return 1

    rev = subprocess.check_output(
        ["git", "-C", str(quantelia_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    VENDOR_DIR.mkdir(parents=True, exist_ok=True)
    files_meta: dict[str, str] = {}
    for name in MIRRORED_FILES:
        src = src_dir / name
        if not src.is_file():
            print(f"FAIL: missing expected Quantelia file: {src}", file=sys.stderr)
            return 1
        data = src.read_bytes().replace(b"\r\n", b"\n")
        dst = VENDOR_DIR / name
        dst.write_bytes(data)
        files_meta[name] = hashlib.sha256(data).hexdigest()

    manifest = {
        "schema": "nerune-quantelia-vendor-v1",
        "upstream_repo": "https://github.com/Cerune-Lang/Quantelia",
        "pinned_commit": rev,
        "removal_trigger": "Replace with declared CPS dependency (Cerune Issue #338) and delete vendor/quantelia/ + scripts/sync_quantelia.py",
        "files_sha256_lf": files_meta,
    }
    ORIGIN_FILE.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"OK: synced {len(files_meta)} Quantelia files from commit {rev[:12]} into {VENDOR_DIR}")
    return 0


def do_check() -> int:
    if not ORIGIN_FILE.is_file():
        print(f"FAIL: missing {ORIGIN_FILE}", file=sys.stderr)
        return 1
    manifest = json.loads(ORIGIN_FILE.read_text(encoding="utf-8"))
    expected: dict[str, str] = manifest.get("files_sha256_lf", {})
    errors: list[str] = []

    for name, exp_hash in expected.items():
        path = VENDOR_DIR / name
        if not path.is_file():
            errors.append(f"missing vendored file: {name}")
            continue
        actual = normalized_sha256(path)
        if actual != exp_hash:
            errors.append(
                f"hash mismatch for {name}: expected {exp_hash[:12]} (Quantelia {manifest['pinned_commit'][:12]}), "
                f"got {actual[:12]} — do NOT edit vendor/quantelia/* directly; edit Quantelia upstream and re-sync"
            )

    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1

    print(
        f"OK: verified {len(expected)} vendored Quantelia files against "
        f"commit {manifest['pinned_commit'][:12]}."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync or verify vendored Quantelia files.")
    parser.add_argument("--sync", type=Path, help="Path to local Quantelia repo to sync from")
    parser.add_argument("--check", action="store_true", help="Verify vendor hashes match SYNC_ORIGIN.json")
    args = parser.parse_args()

    if args.sync:
        return do_sync(args.sync)
    if args.check:
        return do_check()
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
