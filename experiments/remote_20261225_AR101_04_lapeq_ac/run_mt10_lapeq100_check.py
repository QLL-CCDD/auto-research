"""Focused natural MT10-v3 check of LapEq-AC with strong JS weight (lambda_tr=100.0)
after Stage-0a causal postmortem proved lambda_tr=1..4 under-regularizes JS (<= log 2).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from lapeq_core import enforce_fp32
from run_mt10_precheck import atomic_write_json, run_mt10_pilot


def main() -> None:
    enforce_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_file = Path("/home/dengke/qll/ar-exp/AR101-04/results/mt10_v3_lapeq100_check.json")
    payload = {
        "experiment": "AR101-04_mt10_v3_natural_lapeq_lam100",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seed": 101,
        "lambda_tr": 100.0,
        "pilots": [],
    }
    res = run_mt10_pilot(
        algo="sac",
        arm="lapeq_ac",
        seed=101,
        device=device,
        use_cont_emb=False,
        total_env_steps=200_000,
        lambda_tr=100.0,
    )
    payload["pilots"].append(res)
    atomic_write_json(out_file, payload)
    print(f"[DONE] Saved {out_file}", flush=True)


if __name__ == "__main__":
    main()
