#!/usr/bin/env python3
"""CLI entrypoint for AR102-09 (FactoredNash-GPU) Part 0 Native-FP64 A100 Verification."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from part0_suite import run_part0_all


def main() -> None:
    parser = argparse.ArgumentParser(description="AR102-09 FactoredNash-GPU Part 0 A100 FP64 Verification")
    parser.add_argument(
        "--out",
        type=str,
        default=str(SCRIPT_DIR / "results" / "part0_factorednash_checks.json"),
        help="Output JSON path",
    )
    parser.add_argument("--cpu-workers", type=int, default=32, help="Number of CPU workers for fair CPU baseline")
    parser.add_argument(
        "--build-dir",
        type=str,
        default=str(SRC_DIR / "_cuda_build_charnes_fp64"),
        help="Build directory for CUDA SMEM extension",
    )
    args = parser.parse_args()
    run_part0_all(out_path=Path(args.out), build_dir=args.build_dir, cpu_workers=args.cpu_workers)


if __name__ == "__main__":
    main()
