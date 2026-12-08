#!/usr/bin/env bash
set -euo pipefail
echo "REMOTE_PID=$$"
PY="/home/zhaobo/a2r-environments/train/bin/python"
ROOT="/home/zhaobo/qll_auto_research"
LOG="$ROOT/pilot.log"
: > "$LOG"
echo "=== START EXP01 $(date) ===" | tee -a "$LOG"
"$PY" -u "$ROOT/exp01_restoring_field_blindspot/run_pilot.py" 2>&1 | tee -a "$LOG"
echo "=== START EXP02 $(date) ===" | tee -a "$LOG"
"$PY" -u "$ROOT/exp02_latent_bottleneck_collapse/run_pilot.py" 2>&1 | tee -a "$LOG"
echo "=== ALL PILOTS DONE $(date) ===" | tee -a "$LOG"
