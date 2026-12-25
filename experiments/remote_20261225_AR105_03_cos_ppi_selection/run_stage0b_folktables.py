"""Standalone Stage-0b Suite 2 (Folktables ACSIncome & ACSPublicCoverage) Runner + Combiner.

Reuses run_folktables_suite from run_stage0b.py and merges stage0b_imagenetv2.json + stage0b_folktables.json
into the unified stage0b_results.json.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import torch

import run_stage0b as s0b


def main() -> None:
    t0 = time.time()
    base_dir = Path(__file__).resolve().parent
    data_root = Path("/root/qll/ar-exp/AR105-03/data")
    folk_res = s0b.run_folktables_suite(data_root)

    inv2_path = base_dir / "stage0b_imagenetv2.json"
    inv2_res = json.loads(inv2_path.read_text(encoding="utf-8")) if inv2_path.exists() else {}

    payload = {
        "experiment_id": "AR105-03",
        "stage": "Stage-0b",
        "cifar100_status": "deferred_to_tier1_per_external_review_A4",
        "probe_seeds": s0b.PROBE_SEEDS,
        "holdout_seeds_untouched": [101, 202, 303],
        "hardware": {
            "gpu_name": s0b.GPU_NAME,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "allow_tf32": False,
            "dtype": "torch.float32",
        },
        "suite1_vision": {
            "ImageNet-V2": inv2_res,
        },
        "suite2_tabular": folk_res,
        "total_elapsed_sec": round(
            float(inv2_res.get("elapsed_sec", 0.0)) + float(folk_res.get("elapsed_sec", 0.0)), 2
        ),
    }
    s0b.atomic_write_json(base_dir / "stage0b_results.json", payload)
    print(f"\n=== STAGE-0b FOLKTABLES + MERGE COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
