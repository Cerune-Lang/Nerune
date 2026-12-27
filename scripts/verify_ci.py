"""CI verification helper for Nerune:
  1. Checks relative Markdown links across README*.md, docs/, and experiments/.
  2. Verifies Cerune examples across all 4 execution routes (run, run-mir, run-mir --ssa, run-vm)
     and asserts byte-for-byte identical stdout + required check markers.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def check_markdown_links(repo_root: Path) -> int:
    md_files: list[Path] = []
    for name in ("README.md", "README.en.md"):
        p = repo_root / name
        if p.exists():
            md_files.append(p)
    for folder in ("docs", "experiments"):
        base = repo_root / folder
        if base.exists():
            md_files.extend(
                p for p in base.rglob("*.md") if ".venv" not in p.parts
            )

    broken: list[str] = []
    for md in sorted(set(md_files)):
        text = md.read_text(encoding="utf-8")
        # Skip fenced code blocks
        in_fence = False
        for lineno, line in enumerate(text.splitlines(), start=1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in LINK_RE.finditer(line):
                target = m.group(1).strip()
                if (
                    not target
                    or target.startswith("#")
                    or target.startswith("http://")
                    or target.startswith("https://")
                    or target.startswith("mailto:")
                ):
                    continue
                path_part = target.split("#", 1)[0]
                if not path_part:
                    continue
                resolved = (md.parent / path_part).resolve()
                if not resolved.exists():
                    rel_md = md.relative_to(repo_root)
                    broken.append(f"{rel_md}:{lineno}: broken link -> {target}")

    if broken:
        print("Broken relative Markdown links found:")
        for b in broken:
            print("  -", b)
        return 1
    print(f"OK: checked relative links across {len(md_files)} Markdown files (0 broken).")
    return 0


def _run_cmd(cmd: list[str], cwd: Path) -> str:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def check_cerune_routes(repo_root: Path, cerune_bin: str) -> int:
    checks = [
        ("examples/basic_tensor.ceru", None),
        ("examples/tensor_shape.ceru", "NERUNE_TENSOR_SHAPE_OK:\ntrue\ntrue\ntrue\ntrue\ntrue"),
        ("examples/model_semantic_ir_v2.ceru", "ALL_CERUNE_IR_V2_CHECKS_OK:\ntrue"),
        ("examples/dense_weights.ceru", "2.75\n-0.875\n"),
        ("examples/dense_text_checks.ceru", "NERUNE_DENSE_TEXT_OK:" + "\ntrue" * 12),
        ("examples/mlp_inference.ceru", "ALL_NERUNE_NN_STAGE1_OK:\ntrue"),
        ("examples/mlp_train.ceru", "ALL_NERUNE_TRAIN_STAGE2_OK:\ntrue"),
        ("examples/deep_and_smooth_mlp.ceru", "ALL_NERUNE_STAGE3_OK:\ntrue"),
        ("examples/tape_and_classification.ceru", "ALL_NERUNE_STAGE4_OK:\ntrue"),
        ("examples/tensor_foundation.ceru", "ALL_NERUNE_TENSOR_FOUNDATION_OK:\ntrue"),
        ("examples/transformer_block.ceru", "ALL_NERUNE_TRANSFORMER_OK:\ntrue"),
        ("examples/vae_latent.ceru", "ALL_NERUNE_VAE_OK:\ntrue"),
        ("examples/gan_adversarial.ceru", "ALL_NERUNE_GAN_OK:\ntrue"),
        ("examples/diffusion_ddim.ceru", "ALL_NERUNE_DIFFUSION_OK:\ntrue"),
        ("examples/causal_transformer_lm.ceru", "ALL_NERUNE_CAUSAL_LM_OK:\ntrue"),
        ("examples/multilayer_causal_lm.ceru", "ALL_NERUNE_MULTILAYER_LM_OK:\ntrue"),
        ("examples/tokenizer_byte_bpe.ceru", "ALL_NERUNE_TOKENIZER_PHASE11A_OK:\ntrue"),
        ("examples/native_string_lm_chat.ceru", "ALL_NERUNE_NATIVE_STRING_LM_OK:\ntrue"),
        ("examples/nabi_bos_sink_latch.ceru", "ALL_NERUNE_NABI_LATCH_OK:\ntrue"),
        ("examples/bidir_differential_verify.ceru", "ALL_NERUNE_DIFF_VERIFY_OK:\ntrue"),
        ("examples/looped_transformer.ceru", "ALL_NERUNE_LOOPED_OK:\ntrue"),
        ("examples/paletta/program.ceru", "NERUNE_PALETTA_DIFF_VERIFY:\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue"),
        ("examples/paletta/simplify_ce/program.ceru", "NERUNE_PALETTA_SIMPLIFY_CE:\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue\ntrue"),
    ]
    for rel_path, required_substr in checks:
        file_path = str(repo_root / rel_path)
        _run_cmd([cerune_bin, "check", file_path], repo_root)
        routes = [
            ("run", [cerune_bin, "run", file_path]),
            ("run-mir", [cerune_bin, "run-mir", file_path]),
            ("run-mir --ssa", [cerune_bin, "run-mir", file_path, "--ssa"]),
            ("run-vm", [cerune_bin, "run-vm", file_path]),
        ]
        outputs: dict[str, str] = {}
        for label, cmd in routes:
            if rel_path == "examples/dense_weights.ceru":
                cmd.extend(["--file-root", str(repo_root / "examples" / "weights")])
            outputs[label] = _run_cmd(cmd, repo_root).replace("\r\n", "\n")

        ref_out = outputs["run"]
        for label, out in outputs.items():
            if out != ref_out:
                print(f"FAIL: route mismatch on {rel_path}: 'run' vs '{label}'")
                print("--- run ---\n" + ref_out)
                print(f"--- {label} ---\n" + out)
                return 1
        if required_substr is not None and required_substr not in ref_out:
            print(f"FAIL: missing required output marker in {rel_path}: {required_substr!r}")
            print(ref_out)
            return 1
        print(f"OK: {rel_path} passed check + all 4 routes (byte-for-byte identical).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--links", action="store_true", help="Check relative Markdown links")
    parser.add_argument("--cerune", type=str, default=None, help="Path to cerune binary for 4-route verification")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    rc = 0
    if args.links:
        rc |= check_markdown_links(repo_root)
    if args.cerune:
        rc |= check_cerune_routes(repo_root, args.cerune)
    return rc


if __name__ == "__main__":
    sys.exit(main())
