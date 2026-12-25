#!/usr/bin/env python3
"""Run Stage-0a Part A (Analytical Microscope) and Part B (Real MuJoCo Microscope) sequentially on 1 GPU."""
from __future__ import annotations

import sys
import traceback

import stage0a_part_a_analytical
import stage0a_part_b_mujoco


def main() -> int:
    print("=== [1/2] Running Stage-0a Part A: Analytical Microscope ===", flush=True)
    stage0a_part_a_analytical.main()
    print("\n=== [2/2] Running Stage-0a Part B: Real MuJoCo Microscope ===", flush=True)
    stage0a_part_b_mujoco.main()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
