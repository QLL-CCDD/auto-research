#!/usr/bin/env python3
import os, subprocess, sys
if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
    print("historical enqueue script disabled: require AUTO_RESEARCH_MODE=explore", file=sys.stderr)
    sys.exit(2)
subprocess.run(["/opt/conda/bin/python", "-m", "py_compile", "/root/gpufree-data/auto_bench_pilots/bench01_dafc/run_stage3_3d_kappa_phase.py"], check=True)
print("PY_COMPILE_OK")
subprocess.run([
    "/opt/conda/bin/python", "/workspace/auto_queue/gpu_queue_runner.py",
    "--work_dir", "/workspace/auto_queue", "add",
    "--id", "p69_bench01_3d_kappa_phase",
    "--name", "Bench01 Stage3 3D接触相变与DAFC校准: Franka Panda Lift/Can/Square 8策略x4物理环境 (FP32 16-worker)",
    "--cmd", "MUJOCO_GL=osmesa /opt/conda/bin/python -u /root/gpufree-data/auto_bench_pilots/bench01_dafc/run_stage3_3d_kappa_phase.py",
    "--cwd", "/root/gpufree-data/auto_bench_pilots/bench01_dafc",
    "--priority", "69", "--replace"
], check=True)
r = subprocess.run(["/opt/conda/bin/python", "/workspace/auto_queue/gpu_queue_runner.py", "--work_dir", "/workspace/auto_queue", "status"], capture_output=True, text=True, check=True)
for ln in r.stdout.splitlines():
    if any(k in ln for k in ("Daemon", "running", "pending")):
        print(ln)