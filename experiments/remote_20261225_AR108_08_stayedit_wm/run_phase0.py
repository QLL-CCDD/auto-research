"""Unified Phase 0 Orchestrator for AR108-08 StayEdit-WM (<= 0.30 GPUh).

Runs sequentially on the identical physical GPU in strict torch.float32 (allow_tf32=False):
  1. Phase 0a: Theorem 2 exact algebraic & FP32 pole-elimination unit tests
  2. Phase 0b: Patch-local FSQ visual tokenizer ceiling gate (Billiards + Sticky Atari Breakout)
  3. Phase 0c: 5-minute Coupled-Fork Microscope (StayEdit-WM vs B0/Veto1a/Veto1c/Veto1h)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common.tier1_harness import (  # noqa: E402
    atomic_write_json_no_bom,
    enforce_strict_fp32,
)


def main() -> int:
    t0 = time.perf_counter()
    fp32_info = enforce_strict_fp32(seed=101, deterministic=True)
    exp_dir = Path(__file__).resolve().parent
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else exp_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    steps = [
        ("phase0a", [py, "-u", str(exp_dir / "phase0_theorem2_tests.py"), str(out_dir / "phase0a_theorem2_results.json")]),
        ("phase0b", [py, "-u", str(exp_dir / "phase0_tokenizer_gate.py"), str(out_dir / "phase0b_tokenizer_results.json"), str(ckpt_dir)]),
        ("phase0c", [py, "-u", str(exp_dir / "phase0_microscope.py"), str(out_dir / "phase0c_microscope_results.json")]),
    ]

    statuses: dict[str, int] = {}
    for name, cmd in steps:
        print(f"\n================ RUNNING {name} ================", flush=True)
        ts = time.perf_counter()
        proc = subprocess.run(cmd, check=False)
        statuses[name] = int(proc.returncode)
        print(f"================ DONE {name}: rc={proc.returncode} ({time.perf_counter()-ts:.1f}s) ================", flush=True)

    total_s = time.perf_counter() - t0
    summary = {
        "experiment": "AR108-08_phase0_summary",
        "fp32_info": fp32_info,
        "wall_clock_s": total_s,
        "gpuh": total_s / 3600.0,
        "step_return_codes": statuses,
        "all_steps_rc0": all(rc == 0 for rc in statuses.values()),
    }
    for key, fname in [
        ("phase0a", "phase0a_theorem2_results.json"),
        ("phase0b", "phase0b_tokenizer_results.json"),
        ("phase0c", "phase0c_microscope_results.json"),
    ]:
        p = out_dir / fname
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            summary[f"{key}_passed"] = bool(data.get("all_passed", data.get("phase0c_gate_passed", False)))
        else:
            summary[f"{key}_passed"] = False

    sha = atomic_write_json_no_bom(out_dir / "phase0_summary.json", summary)
    print(f"\n[Phase0 Summary] wall_s={total_s:.1f} ({total_s/3600.0:.4f} GPUh) all_rc0={summary['all_steps_rc0']} sha256={sha[:12]}")
    return 0 if summary["all_steps_rc0"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
