#!/usr/bin/env bash
set -euo pipefail

# Phase 2A Online Closed-Loop Recovery Benchmark on HELD-OUT libero_10 (ep_idx in [4..7], 10 tasks x 4 = 40 paired CRN eps).
# Calibrator cal_libero10.json was fit STRICTLY on ep_idx < 4 (zero leakage!).
SHARED="/root/autodl-tmp/vla_shared"
EXP_DIR="${SHARED}/exp_d3_conformal"
DATA_DIR="${EXP_DIR}/data"
RES_DIR="${EXP_DIR}/results"
CAL_JSON="${DATA_DIR}/cal_libero10.json"
mkdir -p "${RES_DIR}"

echo "=== [Phase 2A.0] Extract exact paired Vanilla baseline from Phase 1A (ep_idx 4..7) ==="
bash "${EXP_DIR}/run_d3_job.sh" extract_vanilla_subset.py \
  --data-json "${DATA_DIR}/libero10_t8_r10.json" \
  --out-json "${RES_DIR}/l10_ho_vanilla.json" \
  --start-ep-idx 4 \
  --num-trials 4 \
  --tag l10_ho_vanilla

COMMON="--suite libero_10 --start-ep-idx 4 --num-trials 4 --max-tasks 10 --replan-steps 10 --seed 7 --out-dir ${RES_DIR}"

echo "=== [Phase 2A.1] Ours Full: TV-SCP Tiered Conformal-Recovery (R1+R2, alpha=0.10) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode conformal_recovery --cal-json "${CAL_JSON}" --alpha 0.10 --bon-n 8 --tag l10_ho_conf_recovery_a10

echo "=== [Phase 2A.2] Static Frame-Conformal + Recovery (alpha=0.10, high-FPR false-intervention baseline) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode static_recovery --cal-json "${CAL_JSON}" --alpha 0.10 --bon-n 8 --tag l10_ho_static_rec_a10

echo "=== [Phase 2A.3] Conformal Early-Stop Only (TV-SCP alpha=0.10) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode conformal_early_stop --cal-json "${CAL_JSON}" --alpha 0.10 --tag l10_ho_earlystop_a10

echo "=== [Phase 2A.4] Ablation R1: TV-SCP Triggered Consensus BoN only (alpha=0.10) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode conformal_bon --cal-json "${CAL_JSON}" --alpha 0.10 --bon-n 8 --tag l10_ho_conf_bon_a10

echo "=== [Phase 2A.5] Ablation R2: TV-SCP Triggered Grasp-Aware Retract only (alpha=0.10) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode conformal_retract --cal-json "${CAL_JSON}" --alpha 0.10 --tag l10_ho_conf_retract_a10

echo "=== [Phase 2A.6] Always-On Consensus BoN (N=8 every step, compute upper bound) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode always_bon --bon-n 8 --tag l10_ho_always_bon

echo "=== [Phase 2A.7] Paired CRN Statistical Summary ==="
bash "${EXP_DIR}/run_d3_job.sh" compare_recovery_runs.py \
  --vanilla-json "${RES_DIR}/l10_ho_vanilla.json" \
  --compare-jsons \
    "${RES_DIR}/l10_ho_earlystop_a10.json" \
    "${RES_DIR}/l10_ho_static_rec_a10.json" \
    "${RES_DIR}/l10_ho_conf_bon_a10.json" \
    "${RES_DIR}/l10_ho_conf_retract_a10.json" \
    "${RES_DIR}/l10_ho_conf_recovery_a10.json" \
    "${RES_DIR}/l10_ho_always_bon.json" \
  --out-json "${RES_DIR}/l10_ho_paired_comparison.json"

echo "=== [Phase 2A LIBERO-10 DONE] ==="
