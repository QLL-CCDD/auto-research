#!/usr/bin/env python3
"""Entry point for AR102-09 Stage-0a Pure Native-FP64 A100 GPU Multi-Seed Suite."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR / "src"))

from stage0a_suite import run_stage0a_gpu_all  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="AR102-09 Stage-0a Native-FP64 A100 Multi-Seed GPU Suite")
    ap.add_argument(
        "--out",
        type=Path,
        default=EXP_DIR / "results" / "stage0a_factorednash_full.json",
        help="Output JSON path (atomic write).",
    )
    ap.add_argument(
        "--build-dir",
        type=str,
        default=str(EXP_DIR / "src" / "_cuda_build_charnes_fp64_v3"),
        help="CUDA JIT extension build directory (reuses prebuilt v3 .so).",
    )
    args = ap.parse_args()
    run_stage0a_gpu_all(out_path=args.out, build_dir=args.build_dir)


if __name__ == "__main__":
    main()
