#!/usr/bin/env python3
"""
Google Colab 自动排队抢 GPU 守护程序（零第三方 pip 依赖，纯 Python 标准库）。

核心能力：
1. 通过本机 Chrome / Edge 原生 CDP 端口接管任意 Colab Notebook 标签页，
   或自动拉起带独立持久化 Profile 的专用浏览器窗口（仅首次需手动登录 Google）。
2. 自动排队重试连接 GPU，安全关闭“无法连接到 GPU 后端”弹窗（绝不误点“不使用 GPU 连接”）。
3. 遇到 Google 登录页或 reCAPTCHA / 人机验证时，立即暂停并声音 + 弹窗提醒人工处理，绝不绕过。
4. 抢到 GPU 后立刻播放提示音 + 系统弹窗，并按配置自动运行全部单元格（Ctrl+F9）或指定索引单元格。
5. 实时原子落盘 JSON 状态文件，支持 --probe（单次探活）与 --daemon-status（跨对话轮询查询）。
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from cdp_client import (
    CDPError,
    CDPPage,
    activate_tab,
    is_cdp_ready,
    list_targets,
    open_new_tab,
)
from notifier import notify

BASE_DIR = Path(__file__).resolve().parent
DOM_SCRIPT_PATH = BASE_DIR / "colab_dom.js"
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"

# 跨所有对话与工作区统一复用的持久化目录（共享浏览器登录态、状态文件与日志）
SHARED_STATE_ROOT = Path(r"C:\Users\33539\Desktop\auto\colab-grabber")


DEFAULT_CONFIG: Dict[str, Any] = {
    "browser": "auto",  # auto | chrome | edge | 浏览器可执行文件完整路径
    "cdp_host": "127.0.0.1",
    "cdp_port": 9222,
    "profile_dir": str(SHARED_STATE_ROOT / "browser_profile"),
    "default_url": "https://colab.research.google.com/",
    "retry_interval_sec": 12.0,
    "retry_jitter_sec": 4.0,
    "connecting_poll_sec": 3.0,
    "usage_limit_backoff_sec": 90.0,
    "usage_limit_max_backoff_sec": 300.0,
    "max_attempts": 0,  # 0 表示无限重试直到抢到
    "post_connect_action": "run_all",  # run_all | run_cells | none
    "run_cell_indices": [0],
    "auto_confirm_run_anyway": True,
    "post_connect_delay_sec": 3.0,
    "keep_alive": True,
    "keep_alive_interval_sec": 60.0,
    "auto_regrab_on_disconnect": False,
    "regrab_cooldown_sec": 20.0,
    "enable_sound": True,
    "enable_popup": True,
    "log_file": str(SHARED_STATE_ROOT / "logs" / "grabber.jsonl"),
    "status_file": str(SHARED_STATE_ROOT / "state" / "status.json"),
}


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def is_pid_alive(pid: int) -> bool:
    """跨平台（Windows/POSIX）检查 PID 是否存活。"""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return bool(ok and exit_code.value == STILL_ACTIVE)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def find_browser_executable(browser_pref: str = "auto") -> Optional[str]:
    """查找本机 Chrome 或 Edge 可执行文件路径。"""
    pref = (browser_pref or "auto").strip()
    if pref not in ("auto", "chrome", "edge") and Path(pref).is_file():
        return pref

    chrome_candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        str(Path.home() / r"AppData\Local\Google\Chrome\Application\chrome.exe"),
    ]
    edge_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]

    if pref == "chrome":
        candidates = chrome_candidates
    elif pref == "edge":
        candidates = edge_candidates
    else:
        candidates = chrome_candidates + edge_candidates

    for path in candidates:
        if Path(path).is_file():
            return path
    return None


def load_config(config_path: Path) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if config_path.is_file():
        with config_path.open("r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        if isinstance(user_cfg, dict):
            cfg.update(user_cfg)
    return cfg


def compute_retry_delay(base_sec: float, jitter_sec: float, rng: Optional[random.Random] = None) -> float:
    r = rng or random
    lo = max(3.0, base_sec - jitter_sec * 0.5)
    hi = max(lo + 0.5, base_sec + jitter_sec)
    return round(r.uniform(lo, hi), 2)


def compute_usage_limit_delay(
    consecutive_limits: int,
    base_sec: float,
    max_sec: float,
    rng: Optional[random.Random] = None,
) -> float:
    r = rng or random
    step = min(max_sec, base_sec * (1.5 ** max(0, consecutive_limits - 1)))
    jitter = r.uniform(0.0, min(20.0, step * 0.15))
    return round(min(max_sec, step + jitter), 2)


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _detect_active_colab_bg_job(status_dir: Path, idle_cache_ttl_sec: float = 300.0) -> Optional[Dict[str, Any]]:
    """检测本机是否有存活的 wait_job_done.py --colab-wait 正在监听 Colab 后台 nohup GPU 作业（消除 running_cells=0 伪空卡盲区）。
    当 active_colab_job.json 明确标记 active=False 且距上次核验 <300s 时直接毫秒级返回 None，避免每次 --daemon-status 冷启动 PowerShell CIM (~2.8s)。
    """
    marker_path = status_dir / "active_colab_job.json"
    if marker_path.is_file():
        try:
            data = json.loads(marker_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if data.get("active"):
                    wpid = data.get("watcher_pid")
                    if isinstance(wpid, int) and is_pid_alive(wpid):
                        return data
                else:
                    last_chk = float(data.get("checked_ts") or marker_path.stat().st_mtime)
                    if time.time() - last_chk < idle_cache_ttl_sec:
                        return None
        except Exception:
            pass

    if os.name == "nt":
        try:
            r = subprocess.run(
                [
                    "powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' -and $_.CommandLine -match 'wait_job_done.*--colab-wait' } | Select-Object -First 1 ProcessId,CommandLine | ConvertTo-Json -Compress",
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3.0,
            )
            raw = (r.stdout or "").strip()
            if raw and raw.startswith("{"):
                obj = json.loads(raw)
                wpid = int(obj.get("ProcessId") or 0)
                cmdline = str(obj.get("CommandLine") or "")
                if wpid > 0:
                    import re
                    m_pid = re.search(r"--pid\s+(\d+)", cmdline)
                    m_log = re.search(r"--remote-log\s+(\S+)", cmdline)
                    m_json = re.search(r"--remote-json\s+(\S+)", cmdline)
                    inferred = {
                        "active": True,
                        "watcher_pid": wpid,
                        "remote_pid": int(m_pid.group(1)) if m_pid else None,
                        "remote_log": m_log.group(1).strip("\"'") if m_log else "",
                        "remote_json": m_json.group(1).strip("\"'") if m_json else "",
                        "updated_at": now_str(),
                        "inferred_from_process": True,
                    }
                    try:
                        write_json_atomic(marker_path, inferred)
                    except Exception:
                        pass
                    return inferred
            try:
                write_json_atomic(
                    marker_path,
                    {"active": False, "checked_ts": round(time.time(), 3), "updated_at": now_str()},
                )
            except Exception:
                pass
        except Exception:
            pass
    return None


def read_daemon_status(cfg: Dict[str, Any], tail_lines: int = 8) -> Dict[str, Any]:
    """读取后台守护进程的存活状态、最新状态快照与最近日志，供其他对话轮询。"""
    status_path = Path(cfg["status_file"])
    log_path = Path(cfg["log_file"])
    host = cfg["cdp_host"]
    port = int(cfg["cdp_port"])
    cdp_online = is_cdp_ready(host, port)

    snapshot: Dict[str, Any] = {}
    if status_path.is_file():
        try:
            snapshot = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception as exc:
            snapshot = {"read_error": str(exc)}

    pid = snapshot.get("pid")
    daemon_alive = is_pid_alive(pid) if isinstance(pid, int) else False
    bg_job = _detect_active_colab_bg_job(status_path.parent)
    cell_busy = bool(snapshot.get("running_cells"))
    connected = bool(snapshot.get("connected"))

    recent_events: List[Dict[str, Any]] = []
    if log_path.is_file() and tail_lines > 0:
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-tail_lines:]
            for ln in lines:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    recent_events.append(json.loads(ln))
                except Exception:
                    recent_events.append({"raw": ln})
        except Exception:
            pass

    return {
        "checked_at": now_str(),
        "cdp_online": cdp_online,
        "cdp_endpoint": f"{host}:{port}",
        "daemon_alive": daemon_alive,
        "daemon_pid": pid if isinstance(pid, int) else None,
        "gpu_busy_background": bool(bg_job),
        "schedulable_idle": connected and (not cell_busy) and (not bg_job),
        "active_background_job": bg_job,
        "status_file": str(status_path),
        "snapshot": snapshot,
        "recent_events": recent_events,
    }


@dataclass
class GrabberState:
    attempts: int = 0
    consecutive_usage_limits: int = 0
    connected_since: Optional[float] = None
    cells_triggered: bool = False
    last_state: str = ""
    last_alert_state: str = ""
    last_alert_ts: float = 0.0
    last_keepalive_ts: float = 0.0
    start_ts: float = field(default_factory=time.time)


class ColabGrabber:
    def __init__(
        self,
        cfg: Dict[str, Any],
        target_url: Optional[str] = None,
        tab_match: Optional[str] = None,
        non_interactive: bool = False,
    ) -> None:
        self.cfg = cfg
        self.target_url = (target_url or "").strip() or None
        self.tab_match = (tab_match or "").strip() or None
        self.non_interactive = non_interactive or (not sys.stdin.isatty())
        self.dom_script = DOM_SCRIPT_PATH.read_text(encoding="utf-8")
        self.state = GrabberState()
        self.page: Optional[CDPPage] = None
        self.target_id: Optional[str] = None
        self.log_path = Path(cfg["log_file"])
        self.status_path = Path(cfg["status_file"])
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.status_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, level: str, msg: str, extra: Optional[Dict[str, Any]] = None) -> None:
        line = f"[{now_str()}] [{level:5s}] {msg}"
        print(line, flush=True)
        record = {"ts": now_str(), "level": level, "msg": msg}
        if extra:
            record["extra"] = extra
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def flush_status(
        self,
        page_info: Optional[Dict[str, Any]] = None,
        phase: str = "running",
        error: str = "",
    ) -> Dict[str, Any]:
        info = page_info or {}
        st = info.get("state") or self.state.last_state or "starting"
        needs_human = st in ("login_required", "captcha_required")
        payload: Dict[str, Any] = {
            "pid": os.getpid(),
            "phase": phase,
            "state": st,
            "needs_human_action": needs_human,
            "url": info.get("url") or self.target_url or "",
            "title": info.get("title") or "",
            "runtime_info": info.get("connectText") or info.get("detail") or "",
            "detail": info.get("detail") or "",
            "attempts": self.state.attempts,
            "consecutive_usage_limits": self.state.consecutive_usage_limits,
            "connected": st == "connected",
            "connected_since": (
                datetime.fromtimestamp(self.state.connected_since).strftime("%Y-%m-%d %H:%M:%S")
                if self.state.connected_since
                else None
            ),
            "cells_triggered": self.state.cells_triggered,
            "running_cells": info.get("runningCells"),
            "total_code_cells": info.get("totalCodeCells"),
            "elapsed_sec": int(time.time() - self.state.start_ts),
            "post_connect_action": self.cfg.get("post_connect_action", "run_all"),
            "keep_alive": bool(self.cfg.get("keep_alive", True)),
            "auto_regrab_on_disconnect": bool(self.cfg.get("auto_regrab_on_disconnect", False)),
            "error": error,
            "updated_at": now_str(),
        }
        try:
            write_json_atomic(self.status_path, payload)
        except Exception:
            pass
        return payload

    def ensure_browser(self) -> None:
        host = self.cfg["cdp_host"]
        port = int(self.cfg["cdp_port"])
        if is_cdp_ready(host, port):
            self.log("INFO", f"已检测到运行中的浏览器 CDP 端口 {host}:{port}，直接复用。")
            return

        exe = find_browser_executable(self.cfg.get("browser", "auto"))
        if not exe:
            raise RuntimeError("未找到本机 Chrome 或 Edge，请在 config.json 的 browser 字段填写浏览器完整路径。")

        profile_dir = Path(self.cfg["profile_dir"])
        profile_dir.mkdir(parents=True, exist_ok=True)
        open_url = self.target_url or self.cfg.get("default_url", "https://colab.research.google.com/")

        cmd = [
            exe,
            f"--remote-debugging-port={port}",
            f"--user-data-dir={str(profile_dir)}",
            "--no-first-run",
            "--no-default-browser-check",
            open_url,
        ]
        self.log("INFO", f"正在启动专用浏览器窗口（独立登录态目录：{profile_dir}）...")
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )

        deadline = time.time() + 25.0
        while time.time() < deadline:
            if is_cdp_ready(host, port):
                self.log("INFO", f"浏览器已就绪（CDP {host}:{port}）。")
                return
            time.sleep(0.5)
        raise RuntimeError(
            f"等待浏览器打开 CDP 端口 {host}:{port} 超时。"
            "若该端口被占用，可在 config.json 中更换 cdp_port（例如 9223）。"
        )

    def _pick_colab_target(self, allow_open: bool = True) -> Dict[str, Any]:
        host = self.cfg["cdp_host"]
        port = int(self.cfg["cdp_port"])
        targets = [
            t for t in list_targets(host, port)
            if t.get("type") == "page" and t.get("webSocketDebuggerUrl")
        ]

        # 1. 若命令行明确指定了 target_url，优先找已打开的相同 URL 标签页；没有则新建标签页打开
        if self.target_url:
            for t in targets:
                if self.target_url in (t.get("url") or ""):
                    return t
            if not allow_open:
                raise RuntimeError(f"当前未找到已打开的目标标签页：{self.target_url}")
            self.log("INFO", f"在新标签页打开目标 Colab 链接：{self.target_url}")
            new_t = open_new_tab(self.target_url, host, port)
            time.sleep(1.5)
            return new_t

        # 2. 按关键字匹配已打开的 Colab 标签页
        colab_tabs = [
            t for t in targets
            if "colab.research.google.com" in (t.get("url") or "").lower()
        ]
        if self.tab_match:
            kw = self.tab_match.lower()
            matched = [
                t for t in colab_tabs
                if kw in (t.get("title") or "").lower() or kw in (t.get("url") or "").lower()
            ]
            if matched:
                return matched[0]

        if len(colab_tabs) == 1:
            return colab_tabs[0]

        if len(colab_tabs) > 1:
            if not self.non_interactive:
                print("\n检测到多个已打开的 Colab 标签页，请选择要抢卡的目标：", flush=True)
                for i, t in enumerate(colab_tabs, start=1):
                    print(f"  [{i}] {t.get('title') or '(无标题)'}  |  {t.get('url')}", flush=True)
                raw = input("请输入序号（直接回车默认选 [1]）：").strip()
                idx = int(raw) - 1 if raw.isdigit() and 1 <= int(raw) <= len(colab_tabs) else 0
                return colab_tabs[idx]
            return colab_tabs[0]

        if not allow_open:
            raise RuntimeError("当前浏览器中尚未打开任何 Google Colab 标签页")

        # 3. 尚无 Colab 标签页：交互询问或打开默认 Colab 入口
        if not self.non_interactive:
            print("\n当前浏览器里还没有打开 Colab 页面。", flush=True)
            pasted = input("请粘贴任意 Colab Notebook 链接（直接回车则打开 Colab 首页由你手动点开）：").strip()
            url = pasted if pasted else self.cfg.get("default_url", "https://colab.research.google.com/")
        else:
            url = self.cfg.get("default_url", "https://colab.research.google.com/")

        self.log("INFO", f"打开 Colab 页面：{url}")
        new_t = open_new_tab(url, host, port)
        time.sleep(1.5)
        return new_t

    def attach(self, allow_open: bool = True, activate: bool = True) -> None:
        if self.page is not None:
            self.page.close()
            self.page = None
        target = self._pick_colab_target(allow_open=allow_open)
        self.target_id = target.get("id")
        if activate and self.target_id:
            activate_tab(self.target_id, self.cfg["cdp_host"], int(self.cfg["cdp_port"]))
        self.page = CDPPage(target["webSocketDebuggerUrl"], timeout=20.0)
        if allow_open:
            self.log("INFO", f"已接管标签页：{target.get('title') or '(加载中)'} | {target.get('url')}")

    def _ensure_helper_injected(self) -> None:
        assert self.page is not None
        self.page.evaluate(self.dom_script, await_promise=False)

    def inspect_page(self) -> Dict[str, Any]:
        assert self.page is not None
        self._ensure_helper_injected()
        res = self.page.evaluate("window.__COLAB_GRABBER__.inspect()", await_promise=False)
        return res if isinstance(res, dict) else {"state": "unknown", "detail": str(res)}

    def probe_once(self) -> tuple[int, Dict[str, Any]]:
        """单次无阻塞探活，直接返回退出码与 JSON 结果（不拉起新浏览器、不点击任何按钮）。"""
        host = self.cfg["cdp_host"]
        port = int(self.cfg["cdp_port"])
        if not is_cdp_ready(host, port):
            return 1, {
                "checked_at": now_str(),
                "cdp_online": False,
                "state": "browser_offline",
                "detail": f"CDP {host}:{port} 未在线，可先启动抢卡守护程序",
            }
        try:
            self.attach(allow_open=False, activate=False)
            info = self.inspect_page()
            st = info.get("state", "unknown")
            out = {
                "checked_at": now_str(),
                "cdp_online": True,
                "state": st,
                "needs_human_action": st in ("login_required", "captcha_required"),
                "url": info.get("url", ""),
                "title": info.get("title", ""),
                "runtime_info": info.get("connectText") or info.get("detail") or "",
                "running_cells": info.get("runningCells"),
                "total_code_cells": info.get("totalCodeCells"),
                "detail": info.get("detail", ""),
            }
            if st == "connected":
                return 0, out
            if st in ("login_required", "captcha_required"):
                return 3, out
            return 2, out
        except Exception as exc:
            return 1, {
                "checked_at": now_str(),
                "cdp_online": True,
                "state": "probe_error",
                "detail": str(exc),
            }
        finally:
            if self.page is not None:
                self.page.close()
                self.page = None

    def _alert_once(self, state_key: str, title: str, message: str, cooldown_sec: float = 120.0) -> None:
        now = time.time()
        if self.state.last_alert_state == state_key and (now - self.state.last_alert_ts) < cooldown_sec:
            return
        self.state.last_alert_state = state_key
        self.state.last_alert_ts = now
        notify(
            title=title,
            message=message,
            kind="alert",
            enable_sound=bool(self.cfg["enable_sound"]),
            enable_popup=bool(self.cfg["enable_popup"]),
        )

    def _run_post_connect_action(self) -> None:
        assert self.page is not None
        action = str(self.cfg.get("post_connect_action", "run_all")).strip().lower()
        if action == "none":
            self.log("INFO", "已按配置跳过自动运行单元格（post_connect_action=none）。")
            return

        delay = float(self.cfg.get("post_connect_delay_sec", 3.0))
        if delay > 0:
            self.log("INFO", f"等待 {delay:.1f} 秒让运行时稳定后再触发单元格执行...")
            time.sleep(delay)

        self.page.bring_to_front()
        if action == "run_cells":
            indices = self.cfg.get("run_cell_indices") or [0]
            indices_json = json.dumps([int(i) for i in indices])
            res = self.page.evaluate(
                f"window.__COLAB_GRABBER__.runCellsByIndex({indices_json})",
                await_promise=False,
            )
            self.log("INFO", f"已触发指定单元格执行 {indices}：{res}")
        else:
            # 默认 run_all：发送原生 Ctrl+F9（Colab 标准“全部运行”快捷键）
            self.log("INFO", "正在向 Colab 发送 Ctrl+F9（全部运行所有单元格）...")
            self.page.press_shortcut(key="F9", code="F9", windows_vk=120, ctrl=True)

        # 若弹出“此笔记本并非由 Google 编写”确认框且用户允许自动确认，则点击“仍然运行”
        if self.cfg.get("auto_confirm_run_anyway", True):
            for _ in range(4):
                time.sleep(1.2)
                info = self.inspect_page()
                if info.get("state") == "third_party_warning_dialog":
                    res = self.page.evaluate(
                        "window.__COLAB_GRABBER__.dismissDialogSafe(true)",
                        await_promise=False,
                    )
                    self.log("INFO", f"已自动确认第三方 Notebook 运行提示：{res}")
                    break

    def _handle_connected(self, info: Dict[str, Any]) -> bool:
        """返回 True 表示主循环应结束退出；False 表示继续进入保活监控。"""
        now = time.time()
        elapsed = int(now - self.state.start_ts)
        runtime_desc = info.get("connectText") or info.get("detail") or "已连接"

        if self.state.connected_since is None:
            self.state.connected_since = now
            self.state.consecutive_usage_limits = 0
            self.log(
                "OK",
                f"抢卡成功！共尝试 {self.state.attempts} 次，耗时 {elapsed}s | 运行时：{runtime_desc}",
                extra={"attempts": self.state.attempts, "elapsed_sec": elapsed, "runtime": runtime_desc},
            )
            notify(
                title="Colab 抢卡成功！",
                message=(
                    f"已成功连接到 Colab 运行时！\n"
                    f"页面：{info.get('title', '')}\n"
                    f"状态：{runtime_desc}\n"
                    f"重试次数：{self.state.attempts} 次，总耗时：{elapsed} 秒"
                ),
                kind="success",
                enable_sound=bool(self.cfg["enable_sound"]),
                enable_popup=bool(self.cfg["enable_popup"]),
            )
            if not self.state.cells_triggered:
                self._run_post_connect_action()
                self.state.cells_triggered = True
            self.flush_status(info, phase="connected")

        if not self.cfg.get("keep_alive", True) and not self.cfg.get("auto_regrab_on_disconnect", False):
            self.log("INFO", "未启用保活/断线重抢，程序圆满完成并退出。")
            self.flush_status(info, phase="completed")
            return True

        keep_interval = float(self.cfg.get("keep_alive_interval_sec", 60.0))
        if (now - self.state.last_keepalive_ts) >= keep_interval:
            self.state.last_keepalive_ts = now
            assert self.page is not None
            self.page.evaluate("window.__COLAB_GRABBER__.gentleKeepAlive()", await_promise=False)
            self.flush_status(info, phase="keep_alive")
            self.log(
                "INFO",
                f"[保活心跳] 运行时在线 | {runtime_desc} | 运行中单元格：{info.get('runningCells', 0)}/{info.get('totalCodeCells', '?')}",
            )
        time.sleep(5.0)
        return False

    def run_forever(self) -> None:
        self.flush_status(phase="starting")
        self.ensure_browser()
        self.attach()
        max_attempts = int(self.cfg.get("max_attempts", 0))
        self.log(
            "INFO",
            f"开始监控并自动排队抢卡 | 重试间隔={self.cfg['retry_interval_sec']}s±{self.cfg['retry_jitter_sec']}s "
            f"| 抢到后动作={self.cfg['post_connect_action']} | 保活={self.cfg['keep_alive']} | 断线重抢={self.cfg['auto_regrab_on_disconnect']}",
        )

        while True:
            try:
                info = self.inspect_page()
            except CDPError as exc:
                self.log("WARN", f"CDP 连接中断（可能页面刷新或切换）：{exc}，3 秒后尝试重新接管标签页...")
                self.flush_status(phase="reattaching", error=str(exc))
                time.sleep(3.0)
                try:
                    self.attach()
                except Exception as exc2:
                    self.log("WARN", f"重新接管失败：{exc2}，5 秒后重试...")
                    self.flush_status(phase="reattach_failed", error=str(exc2))
                    time.sleep(5.0)
                continue

            st = info.get("state", "unknown")
            detail = info.get("detail", "")
            if st != self.state.last_state:
                self.log("INFO", f"状态变化：{self.state.last_state or 'init'} -> {st} | {detail}")
                self.state.last_state = st
                self.flush_status(info, phase="polling")

            if st == "login_required":
                self.flush_status(info, phase="waiting_human")
                self._alert_once(
                    "login_required",
                    "Colab 需要手动登录",
                    "请在打开的浏览器窗口中登录 Google 账号并打开目标 Notebook，程序检测到已进入页面后会自动继续。",
                )
                time.sleep(4.0)
                continue

            if st == "captcha_required":
                self.flush_status(info, phase="waiting_human")
                self._alert_once(
                    "captcha_required",
                    "Colab 需要人工完成人机验证",
                    "检测到人机验证（reCAPTCHA），程序已自动暂停。\n请亲自在浏览器窗口完成验证，完成后程序会自动恢复抢卡。",
                )
                time.sleep(4.0)
                continue

            if st == "loading":
                time.sleep(2.5)
                continue

            if st == "connected":
                should_exit = self._handle_connected(info)
                if should_exit:
                    return
                continue

            # 若之前已经连接成功，现在掉线了
            if self.state.connected_since is not None and st in ("disconnected", "gpu_unavailable_dialog", "usage_limit_dialog"):
                self.state.connected_since = None
                self.state.cells_triggered = False
                if not self.cfg.get("auto_regrab_on_disconnect", False):
                    self.log("WARN", "检测到运行时已断开连接，当前未启用断线自动重抢，程序停止。")
                    self.flush_status(info, phase="disconnected_stopped")
                    notify(
                        title="Colab 运行时已断开",
                        message="检测到已连接的 Colab 运行时断开，程序已停止（如需断线自动重抢，请在 config.json 开启 auto_regrab_on_disconnect）。",
                        kind="warn",
                        enable_sound=bool(self.cfg["enable_sound"]),
                        enable_popup=bool(self.cfg["enable_popup"]),
                    )
                    return
                cooldown = float(self.cfg.get("regrab_cooldown_sec", 20.0))
                self.log("WARN", f"检测到运行中断线！冷却 {cooldown:.0f}s 后自动重新排队抢卡...")
                self.flush_status(info, phase="regrab_cooldown")
                time.sleep(cooldown)

            if st == "connecting":
                time.sleep(float(self.cfg.get("connecting_poll_sec", 3.0)))
                continue

            if st == "third_party_warning_dialog":
                if self.cfg.get("auto_confirm_run_anyway", True):
                    assert self.page is not None
                    res = self.page.evaluate("window.__COLAB_GRABBER__.dismissDialogSafe(true)", await_promise=False)
                    self.log("INFO", f"处理第三方 Notebook 提示弹窗：{res}")
                time.sleep(2.0)
                continue

            if st in ("gpu_unavailable_dialog", "usage_limit_dialog"):
                assert self.page is not None
                res = self.page.evaluate("window.__COLAB_GRABBER__.dismissDialogSafe(false)", await_promise=False)
                self.log("INFO", f"关闭排队/无卡提示弹窗（严禁降级 CPU）：{res}")
                if st == "usage_limit_dialog":
                    self.state.consecutive_usage_limits += 1
                    wait_s = compute_usage_limit_delay(
                        self.state.consecutive_usage_limits,
                        float(self.cfg.get("usage_limit_backoff_sec", 90.0)),
                        float(self.cfg.get("usage_limit_max_backoff_sec", 300.0)),
                    )
                    self.log("WARN", f"Colab 提示配额/使用量限制（连续第 {self.state.consecutive_usage_limits} 次），退避 {wait_s}s 后再试...")
                else:
                    self.state.consecutive_usage_limits = 0
                    wait_s = compute_retry_delay(
                        float(self.cfg.get("retry_interval_sec", 12.0)),
                        float(self.cfg.get("retry_jitter_sec", 4.0)),
                    )
                    self.log("INFO", f"当前 GPU 池繁忙/排队中，等待 {wait_s}s 后发起下一次尝试...")
                self.flush_status(info, phase="backing_off")
                time.sleep(wait_s)
                continue

            if st == "disconnected":
                if max_attempts > 0 and self.state.attempts >= max_attempts:
                    self.log("WARN", f"已达到最大尝试次数 {max_attempts}，停止重试。")
                    self.flush_status(info, phase="max_attempts_reached")
                    return
                self.state.attempts += 1
                assert self.page is not None
                res = self.page.evaluate("window.__COLAB_GRABBER__.clickConnect()", await_promise=False)
                self.log("INFO", f"[第 {self.state.attempts} 次抢卡] 点击连接按钮：{res}")
                self.flush_status(info, phase="clicking_connect")
                wait_s = compute_retry_delay(
                    float(self.cfg.get("retry_interval_sec", 12.0)),
                    float(self.cfg.get("retry_jitter_sec", 4.0)),
                )
                time.sleep(min(3.0, wait_s))
                continue

            # unknown 状态保守等待
            time.sleep(4.0)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Google Colab 自动排队抢 GPU 守护程序")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="配置文件路径（默认 config.json）")
    p.add_argument("--url", type=str, default="", help="直接指定任意 Colab Notebook URL")
    p.add_argument("--tab-match", type=str, default="", help="按标题/URL 关键字接管已打开的 Colab 标签页")
    p.add_argument("--port", type=int, default=0, help="覆盖 CDP 调试端口（默认 9222）")
    p.add_argument("--browser", type=str, default="", help="指定浏览器：auto / chrome / edge 或完整路径")
    p.add_argument("--action", type=str, choices=["run_all", "run_cells", "none"], default="", help="抢到 GPU 后的动作")
    p.add_argument("--cells", type=str, default="", help="当 --action run_cells 时指定逗号分隔单元格索引，如 0,1")
    p.add_argument("--interval", type=float, default=0.0, help="覆盖重试基础间隔（秒）")
    p.add_argument("--status-file", type=str, default="", help="覆盖实时状态 JSON 落盘路径")
    p.add_argument("--no-keep-alive", action="store_true", help="抢到并执行后立即退出，不保持保活")
    p.add_argument("--stop-on-connected", action="store_true", help="同 --no-keep-alive：抢到并执行完毕即干净退出")
    p.add_argument("--regrab", action="store_true", help="运行时意外断线后自动重新排队抢卡")
    p.add_argument("--non-interactive", action="store_true", help="非交互模式（适合后台守护与 Agent 调用，绝不等待 stdin）")
    p.add_argument("--no-sound", action="store_true", help="关闭提示音")
    p.add_argument("--no-popup", action="store_true", help="关闭系统弹窗")
    p.add_argument("--dry-check", action="store_true", help="仅做环境与配置自检，不拉起浏览器")
    p.add_argument("--probe", action="store_true", help="单次无阻塞探活，输出一行 JSON 状态并退出（0=已连接,2=未连接,3=需人工,1=离线/异常）")
    p.add_argument("--daemon-status", action="store_true", help="输出当前后台守护进程存活状态、最新 status.json 与最近日志（JSON）")
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    cfg = load_config(Path(args.config))

    if args.port > 0:
        cfg["cdp_port"] = args.port
    if args.browser:
        cfg["browser"] = args.browser
    if args.action:
        cfg["post_connect_action"] = args.action
    if args.cells:
        cfg["run_cell_indices"] = [int(x.strip()) for x in args.cells.split(",") if x.strip()]
    if args.interval > 0:
        cfg["retry_interval_sec"] = args.interval
    if args.status_file:
        cfg["status_file"] = args.status_file
    if args.no_keep_alive or args.stop_on_connected:
        cfg["keep_alive"] = False
    if args.regrab:
        cfg["auto_regrab_on_disconnect"] = True
    if args.no_sound:
        cfg["enable_sound"] = False
    if args.no_popup:
        cfg["enable_popup"] = False

    if args.daemon_status:
        print(json.dumps(read_daemon_status(cfg), ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.probe:
        grabber = ColabGrabber(cfg, target_url=args.url, tab_match=args.tab_match, non_interactive=True)
        code, payload = grabber.probe_once()
        print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
        return code

    if args.dry_check:
        exe = find_browser_executable(cfg.get("browser", "auto"))
        print("=== Colab 自动抢卡程序环境自检 ===", flush=True)
        print(f"Python 版本     : {sys.version.split()[0]}", flush=True)
        print(f"配置文件        : {args.config}", flush=True)
        print(f"DOM 辅助脚本    : {DOM_SCRIPT_PATH} ({'OK' if DOM_SCRIPT_PATH.is_file() else 'MISSING'})", flush=True)
        print(f"共享登录目录    : {cfg['profile_dir']}", flush=True)
        print(f"状态 JSON 文件  : {cfg['status_file']}", flush=True)
        print(f"检测到浏览器    : {exe or '未找到'}", flush=True)
        print(f"CDP 目标        : {cfg['cdp_host']}:{cfg['cdp_port']} (当前在线={is_cdp_ready(cfg['cdp_host'], int(cfg['cdp_port']))})", flush=True)
        print(f"抢到后动作      : {cfg['post_connect_action']} (cells={cfg['run_cell_indices']})", flush=True)
        print(f"保活 / 断线重抢 : keep_alive={cfg['keep_alive']}, auto_regrab={cfg['auto_regrab_on_disconnect']}", flush=True)
        return 0 if (exe and DOM_SCRIPT_PATH.is_file()) else 1

    grabber = ColabGrabber(
        cfg,
        target_url=args.url,
        tab_match=args.tab_match,
        non_interactive=bool(args.non_interactive),
    )
    try:
        grabber.run_forever()
    except KeyboardInterrupt:
        grabber.log("INFO", "用户按下 Ctrl+C，已安全停止抢卡守护程序。")
        grabber.flush_status(phase="stopped_by_user")
    except Exception as exc:
        grabber.log("ERROR", f"守护程序异常退出：{exc}")
        grabber.flush_status(phase="error", error=str(exc))
        raise
    finally:
        if grabber.page is not None:
            grabber.page.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
