#!/usr/bin/env bash
set -euo pipefail

# Phase 2 Online Closed-Loop Recovery Benchmark on HELD-OUT libero_spatial episodes (ep_idx in [4..11], 10 tasks x 8 = 80 paired CRN eps).
# Note: Calibrator cal_spatial.json was fit STRICTLY on ep_idx < 4 (zero leakage!).
SHARED="/root/autodl-tmp/vla_shared"
EXP_DIR="${SHARED}/exp_d3_conformal"
DATA_DIR="${EXP_DIR}/data"
RES_DIR="${EXP_DIR}/results"
CAL_JSON="${DATA_DIR}/cal_spatial.json"
mkdir -p "${RES_DIR}"

COMMON="--suite libero_spatial --start-ep-idx 4 --num-trials 8 --max-tasks 10 --replan-steps 10 --seed 7 --out-dir ${RES_DIR}"

echo "=== [Phase 2S.1] Vanilla baseline (paired CRN on held-out ep_idx 4..11) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode vanilla --tag sp_ho_vanilla

echo "=== [Phase 2S.2] Conformal Early-Stop Only (TV-SCP alpha=0.10) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode conformal_early_stop --cal-json "${CAL_JSON}" --alpha 0.10 --tag sp_ho_earlystop_a10

echo "=== [Phase 2S.3] Static Frame-Conformal + Recovery (high-FPR false-intervention baseline) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode static_recovery --cal-json "${CAL_JSON}" --alpha 0.10 --tag sp_ho_static_rec_a10

echo "=== [Phase 2S.4] Ours Full: TV-SCP Tiered Conformal-Recovery (R1+R2, alpha=0.10) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode conformal_recovery --cal-json "${CAL_JSON}" --alpha 0.10 --bon-n 8 --tag sp_ho_conf_recovery_a10

echo "=== [Phase 2S.5] Always-On Consensus BoN (N=8 every step) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode always_bon --bon-n 8 --tag sp_ho_always_bon

echo "=== [Phase 2S.6] Paired CRN Statistical Summary ==="
bash "${EXP_DIR}/run_d3_job.sh" compare_recovery_runs.py \
  --vanilla-json "${RES_DIR}/sp_ho_vanilla.json" \
  --compare-jsons \
    "${RES_DIR}/sp_ho_earlystop_a10.json" \
    "${RES_DIR}/sp_ho_static_rec_a10.json" \
    "${RES_DIR}/sp_ho_conf_recovery_a10.json" \
    "${RES_DIR}/sp_ho_always_bon.json" \
  --out-json "${RES_DIR}/sp_ho_paired_comparison.json"

echo "=== [Phase 2 LIBERO-SPATIAL DONE] ==="
