#!/usr/bin/env bash
set -euo pipefail
export MODELSCOPE_CACHE=/root/gpufree-data/ms_cache
export HF_HOME=/root/gpufree-data/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1

cd /root/gpufree-data/rua_research/rua01_phase_budget
mkdir -p results logs

echo "=== [P58 PRE-FLIGHT SMOKE CHECK: 12mm x 1 seed x 2 eps] ==="
/opt/conda/bin/python run_pilot.py \
  --out_json results/rua01_smoke.json \
  --episodes_per_cell 2 \
  --seeds 0 \
  --clearances_mm 12 \
  --max_token_budget 900 \
  2>&1 | tee logs/rua01_smoke.log

/opt/conda/bin/python - << 'PYEOF'
import json
d = json.load(open("results/rua01_smoke.json"))
best_sr = max(v["sr"] for v in d["overall"].values())
print(f"[SMOKE GATE] best_sr={best_sr:.3f}")
if best_sr <= 0.0:
    raise SystemExit("SMOKE GATE FAILED: all methods 0% on 12mm, aborting full run to save GPU!")
PYEOF

echo "=== [P58 FULL PILOT: 12/7/4mm x 3 seeds x 4 eps] ==="
/opt/conda/bin/python run_pilot.py \
  --out_json results/rua01_qwen3_4b_fp32_pilot.json \
  --episodes_per_cell 4 \
  --seeds 0,1,2 \
  --clearances_mm 12,7,4 \
  --max_token_budget 1100 \
  2>&1 | tee logs/rua01_pilot.log
