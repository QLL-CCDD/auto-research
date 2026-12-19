# -*- coding: utf-8 -*-
"""Windows 计划任务 AutoResearch-GPT-Bridge 每分钟跑一次：GPT 委托宿主单轮（gpt_bridge_host.py tick）。

零 token：信箱里没有 `[GPT委托]` 信时什么都不做。gpt_bridge.lock 保证单实例；输出追加到 gpt_bridge.log。
安装见 docs/GPT_BRIDGE.md「GPT 侧部署」。
"""
import contextlib
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
os.environ["AUTO_RESEARCH_MODE"] = "explore"  # the bridge sends/acks mail and its workers enqueue GPU tasks
sys.path.insert(0, str(HERE))

import gpt_bridge_host as gb  # noqa: E402

log = gb.QUEUE_DIR / "gpt_bridge.log"
try:
    if log.exists() and log.stat().st_size > 5_000_000:
        log.replace(log.with_suffix(".log.1"))
except OSError:
    pass
with open(log, "a", encoding="utf-8") as fh, contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
    try:
        gb.main(["tick"])
    except BaseException as exc:  # noqa: BLE001
        print(f"{time.strftime('%m-%d %H:%M:%S')} TICK_ERROR {type(exc).__name__}: {exc}")
