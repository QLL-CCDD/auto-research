#!/usr/bin/env bash
set -euo pipefail

# Phase 3 (v2 Bit-Exact Paired CRN): 0ms Two-Tier Conformal-Recovery on strictly held-out libero_10 (ep_idx 4..7, 40 eps).
# Every episode explicitly seeds env.seed(ep_seed) before env.reset() -> strictly 0/40 untriggered CRN diffs!
SHARED="/root/autodl-tmp/vla_shared"
EXP_DIR="${SHARED}/exp_d3_conformal"
DATA_DIR="${EXP_DIR}/data"
RES_DIR="${EXP_DIR}/results_v2"
CAL_0MS="${DATA_DIR}/cal_libero10_0ms.json"
mkdir -p "${RES_DIR}"

echo "=== [Phase 3L.0] Export 0ms TV-SCP + Step-Level Curvature Gate Calibrator (fit ONLY on ep_idx < 4) ==="
bash "${EXP_DIR}/run_d3_job.sh" conformal_eval.py \
  --data-json "${DATA_DIR}/libero10_t8_r10.json" \
  --n-splits 5 \
  --cal-ep-idx-lt 4 \
  --export-0ms-cal-json "${CAL_0MS}"

COMMON="--suite libero_10 --start-ep-idx 4 --num-trials 4 --max-tasks 10 --replan-steps 10 --seed 7 --out-dir ${RES_DIR}"

echo "=== [Phase 3L.1] True Bit-Exact Vanilla baseline (ep_idx 4..7) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode vanilla --tag l10_v2_vanilla

echo "=== [Phase 3L.2] 0ms TV-SCP Early-Stop Only (alpha=0.05) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode conformal_early_stop --cal-json "${CAL_0MS}" --alpha 0.05 --tag l10_v2_earlystop_a05

echo "=== [Phase 3L.3] Preventive Tier Only: 0ms Curvature-Gated Consensus BoN (gamma=0.30, N=8) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode conformal_curv_bon --cal-json "${CAL_0MS}" --alpha 0.05 --prev-gamma 0.30 --bon-n 8 --tag l10_v2_curv_bon_g30

echo "=== [Phase 3L.4] Ours Full Two-Tier: 0ms Curvature-BoN (g=0.30) + Strict TV-SCP (a=0.05) Safe-Anchor Retract ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode conformal_twotier --cal-json "${CAL_0MS}" --alpha 0.05 --prev-gamma 0.30 --retract-confirm-steps 2 --bon-n 8 --tag l10_v2_twotier_a05_g30

echo "=== [Phase 3L.5] Static Frame-Conformal + Recovery (alpha=0.10, high-FPR harm baseline) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode static_recovery --cal-json "${CAL_0MS}" --alpha 0.10 --bon-n 8 --tag l10_v2_static_rec_a10

echo "=== [Phase 3L.6] Always-On Consensus BoN (N=8 every step, compute upper bound) ==="
bash "${EXP_DIR}/run_d3_job.sh" eval_conformal_recovery.py ${COMMON} --mode always_bon --bon-n 8 --tag l10_v2_always_bon

echo "=== [Phase 3L.7] Bit-Exact Paired CRN Statistical Summary ==="
bash "${EXP_DIR}/run_d3_job.sh" compare_recovery_runs.py \
  --vanilla-json "${RES_DIR}/l10_v2_vanilla.json" \
  --compare-jsons \
    "${RES_DIR}/l10_v2_earlystop_a05.json" \
    "${RES_DIR}/l10_v2_static_rec_a10.json" \
    "${RES_DIR}/l10_v2_curv_bon_g30.json" \
    "${RES_DIR}/l10_v2_twotier_a05_g30.json" \
    "${RES_DIR}/l10_v2_always_bon.json" \
  --out-json "${RES_DIR}/l10_v2_paired_comparison.json"

echo "=== [Phase 3 LIBERO-10 v2 DONE] ==="
