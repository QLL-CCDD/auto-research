#!/usr/bin/env python3
import os, subprocess, sys
if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
    print("historical enqueue script disabled: require AUTO_RESEARCH_MODE=explore", file=sys.stderr)
    sys.exit(2)
subprocess.run(["/opt/conda/bin/python", "-m", "py_compile", "/root/gpufree-data/auto_bench_pilots/bench01_dafc/run_stage4_confounder_free_micropert.py"], check=True)
print("PY_COMPILE_OK")
subprocess.run([
    "/opt/conda/bin/python", "/workspace/auto_queue/gpu_queue_runner.py",
    "--work_dir", "/workspace/auto_queue", "add",
    "--id", "p72_bench01_confounder_free_micropert",
    "--name", "Bench01 Stage4 无混杂24策略闭环微扰排序定律: Lift/Can/Square Naive vs ExactPhys vs MicroPert (FP32 16-worker)",
    "--cmd", "MUJOCO_GL=osmesa /opt/conda/bin/python -u /root/gpufree-data/auto_bench_pilots/bench01_dafc/run_stage4_confounder_free_micropert.py",
    "--cwd", "/root/gpufree-data/auto_bench_pilots/bench01_dafc",
    "--priority", "72", "--replace"
], check=True)
r = subprocess.run(["/opt/conda/bin/python", "/workspace/auto_queue/gpu_queue_runner.py", "--work_dir", "/workspace/auto_queue", "status"], capture_output=True, text=True, check=True)
for ln in r.stdout.splitlines():
    if any(k in ln for k in ("Daemon", "running", "pending")):
        print(ln)