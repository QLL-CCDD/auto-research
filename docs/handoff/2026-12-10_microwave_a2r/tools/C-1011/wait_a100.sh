#!/usr/bin/env bash
# usage: wait_job.sh <queue job id>   -- returns when the job leaves queued/running
id=$1; host=${2:-autodl-ql}
for i in $(seq 1 480); do
  st=$(timeout 50 ssh -o BatchMode=yes $host "/home/ma-user/work/a2r-m4-hongru/venv-sim/bin/python /home/ma-user/work/qll/qll_gpu_queue.py status" 2>/dev/null)
  if [ -n "$st" ] && echo "$st" | grep -qE "$id \[(done|failed|cancelled)"; then echo "$st" | grep "$id"; exit 0; fi
  sleep 45
done
echo timeout; exit 1
