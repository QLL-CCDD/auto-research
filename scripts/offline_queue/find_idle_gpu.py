#!/usr/bin/env python3
"""Dynamic idle GPU finder across all authorized SSH hosts (excluding 4090_youxian1/2 & 48571)."""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess

# Authorized candidate pool with verified Python environments (NEVER touch 4090_youxian1/2 or 48571)
CANDIDATES = [
    ("4090_first_use", "/root/miniconda3/bin/python", "PYTHONPATH=/root/autodl-tmp/nv3_pydeps:/root/autodl-tmp/nv5_pydeps:/root/autodl-tmp/ar_mw_pydeps"),
    ("qianlei-2", "/root/miniconda3/bin/python", "PYTHONPATH=/root/autodl-tmp/nv3_pydeps:/root/autodl-tmp/nv5_pydeps:/root/autodl-tmp/nv9_pydeps:/root/nv4_pydeps_sg:/root/autodl-tmp/ar_mw_pydeps"),
    ("4090-C", "/home/zhaobo/a2r-environments/envs/train-3de9461f2664/bin/python", "PYTHONPATH=/home/zhaobo/nv3_work/pydeps:/home/zhaobo/flipcup-progress-20261105/pydeps"),
    ("4090-D", "/home/zhaobo/a2r-e10/py311/bin/python", "PYTHONPATH=/home/zhaobo/wave_mt50_sota/pydeps:/home/zhaobo/nv4_pydeps_sg taskset -c 0-11,14-31"),
    ("4090-A", "/home/zhaobo/a2r-e10/py311/bin/python", "PYTHONPATH=/home/zhaobo/wave_mt50_sota/pydeps"),
    ("4090-B", "/home/zhaobo/a2r-e10/py311/bin/python", "unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY; PYTHONPATH=/home/zhaobo/wave_mt50_sota/pydeps"),
    ("4090-E", "/home/bozhao/a2r-e10/py311/bin/python", ""),
    ("5090-A", "/home/zyl5090/a2r-e10/py311/bin/python", "VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json"),
]


def get_registered_hosts() -> dict[str, str]:
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env.pop("HTTP_PROXY", None)
    env.pop("HTTPS_PROXY", None)
    reg: dict[str, str] = {}
    try:
        out = subprocess.check_output(
            ["python", r"C:\Users\33539\gpu-manager\client.py", "status"],
            text=True, encoding="utf-8", errors="replace", env=env, timeout=6,
        )
        for line in out.splitlines():
            if "登记任务:" in line:
                parts = [p.strip() for p in line.split("|")]
                host_col = parts[0].split()
                host_name = host_col[-2] if len(host_col) >= 2 else ""
                task_str = line.split("登记任务:", 1)[1].strip()
                if host_name and task_str != "-":
                    reg[host_name] = task_str
    except Exception:
        pass
    return reg


def probe_host(item: tuple[str, str, str], reg: dict[str, str]) -> dict:
    host, py_path, prefix = item
    try:
        r = subprocess.run(
            [
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                "-o", "ServerAliveInterval=4", "-o", "ServerAliveCountMax=1",
                host,
                "nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=9,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return {"host": host, "reachable": False, "idle": False, "reason": "unreachable"}
        gpus = []
        for ln in r.stdout.strip().splitlines():
            cols = [c.strip() for c in ln.split(",")]
            if len(cols) < 6:
                continue
            idx, name, mem_used, mem_tot, util, temp = (
                int(cols[0]), cols[1], int(cols[2]), int(cols[3]), int(cols[4]), int(cols[5])
            )
            free_mib = mem_tot - mem_used
            reg_task = reg.get(host, "")
            is_idle = (not reg_task) and (util < 25) and (free_mib >= 12288)
            gpus.append({
                "gpu": idx, "name": name, "used_mib": mem_used, "total_mib": mem_tot,
                "free_mib": free_mib, "util_pct": util, "temp_c": temp,
                "registered_task": reg_task, "idle": is_idle,
            })
        any_idle = any(g["idle"] for g in gpus)
        return {"host": host, "reachable": True, "idle": any_idle, "python": py_path, "prefix": prefix, "gpus": gpus}
    except Exception as exc:
        return {"host": host, "reachable": False, "idle": False, "reason": str(exc)[:80]}


def main() -> None:
    reg = get_registered_hosts()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(lambda it: probe_host(it, reg), CANDIDATES))
    idle_list = [r for r in results if r.get("idle")]
    print(json.dumps({"idle_hosts": [r["host"] for r in idle_list], "details": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
