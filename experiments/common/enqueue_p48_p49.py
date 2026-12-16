#!/usr/bin/env python3
import os, subprocess, sys
if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
    print("historical enqueue script disabled: require AUTO_RESEARCH_MODE=explore", file=sys.stderr)
    sys.exit(2)
jobs = [
    (
        "p48_bench01_dafc_dual_probe",
        "Bench01 Pilot Part B (DAFC双轴探针): 4策略x2LIBERO套件 Clean/Vis/Phys去接触补贴实测 (FP32 CRN)",
        "bash /root/gpufree-data/auto_bench_pilots/run_p48_bench01_dafc.sh",
        "/root/gpufree-data/auto_bench_pilots",
        "48",
    ),
    (
        "p49_bench02_vpa_pdar_pilot",
        "Bench02 Pilot (VPA-PDAR相位路由): LIBERO-10运行时掉物干预 SmolVLA+Pi0.5 Vanilla/PromptRewrite/PDAR (FP32 CRN)",
        "bash /root/gpufree-data/auto_bench_pilots/run_p49_bench02_vpa_pdar.sh",
        "/root/gpufree-data/auto_bench_pilots",
        "49",
    ),
]
for jid, name, cmd, cwd, pri in jobs:
    subprocess.run([
        "/opt/conda/bin/python", "/workspace/auto_queue/gpu_queue_runner.py",
        "--work_dir", "/workspace/auto_queue", "add",
        "--id", jid, "--name", name, "--cmd", cmd, "--cwd", cwd, "--priority", pri, "--replace"
    ], check=True)
r = subprocess.run([
    "/opt/conda/bin/python", "/workspace/auto_queue/gpu_queue_runner.py",
    "--work_dir", "/workspace/auto_queue", "status"
], capture_output=True, text=True, check=True)
for ln in r.stdout.splitlines():
    if any(k in ln for k in ("Daemon", "running", "pending")):
        print(ln)