#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/vla_shared/exp_d4_viewtta
bash /root/autodl-tmp/vla_shared/exp_d4_viewtta/scripts/run_viewtta_exp.sh \
  d4_asift_v3_homog_curve 8407 asift_v3_homog clean,mild,moderate,severe,severe_neg,clean 5
