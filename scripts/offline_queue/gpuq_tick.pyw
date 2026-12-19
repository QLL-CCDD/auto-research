# -*- coding: utf-8 -*-
"""Windows 计划任务 AutoResearch-GPUQ-Dispatcher 每分钟跑一次：分发器单轮（gpu_queue.py dispatch）。

用计划任务而不是对话里的守护进程：Antigravity 服务重启会清掉对话的后台任务和定时器（12-15、12-17 都出过），
计划任务不受影响。单轮约 3 秒；gpu_dispatcher.lock 保证同一时刻只有一轮在跑。输出追加到 gpu_dispatcher.log。
安装：见 docs/GPU_QUEUE.md「分发器部署」。
"""
import contextlib
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
os.environ["AUTO_RESEARCH_MODE"] = "explore"  # this task is the queue's dispatcher, an explore-mode actor
sys.path.insert(0, str(HERE))

import gpu_queue  # noqa: E402

log = gpu_queue.QUEUE_DIR / "gpu_dispatcher.log"
try:
    if log.exists() and log.stat().st_size > 5_000_000:
        log.replace(log.with_suffix(".log.1"))
except OSError:
    pass
with open(log, "a", encoding="utf-8") as fh, contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
    try:
        gpu_queue.main(["dispatch"])
    except BaseException as exc:  # noqa: BLE001 - never leave a silent dead tick
        print(f"{time.strftime('%m-%d %H:%M:%S')} TICK_ERROR {type(exc).__name__}: {exc}")
