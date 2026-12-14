"""Silent single-instance autostart & watchdog entry for Colab GPU Grabber (CDP 127.0.0.1:9222)."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(r"C:\Users\33539\Desktop\auto\colab-grabber")
GRABBER_SCRIPT = ROOT / "colab_grabber.py"
STATUS_FILE = ROOT / "state" / "status.json"
LOG_DIR = ROOT / "logs"
AUTOSTART_LOG = LOG_DIR / "autostart.log"
PYTHONW_EXE = Path(r"E:\miniconda3\pythonw.exe")
PYTHON_EXE = Path(r"E:\miniconda3\python.exe")
FALLBACK_URL = "https://colab.research.google.com/drive/1SJAtxlLkZHfA01WC8mE-XWEmW6QC4U4F"


def _is_pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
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


def _read_active_daemon() -> tuple[bool, int, str]:
    url = FALLBACK_URL
    if STATUS_FILE.is_file():
        try:
            data = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
            u = str(data.get("url") or "").strip()
            if u.startswith("https://colab.research.google.com/"):
                url = u
            pid = int(data.get("pid") or 0)
            if _is_pid_alive(pid):
                return True, pid, url
        except Exception:
            pass
    return False, 0, url


def main() -> int:
    check_only = "--check" in sys.argv
    # Acquire per-session named mutex to avoid concurrent watchdog/logon race
    mutex = ctypes.windll.kernel32.CreateMutexW(None, False, "Local\\AutoResearch_ColabGrabber_AutoStart")
    last_err = ctypes.windll.kernel32.GetLastError()
    ERROR_ALREADY_EXISTS = 183
    if last_err == ERROR_ALREADY_EXISTS and not check_only:
        return 0

    try:
        alive, pid, target_url = _read_active_daemon()
        if check_only:
            print(json.dumps({"daemon_alive": alive, "pid": pid, "target_url": target_url}, ensure_ascii=False))
            return 0
        if alive:
            return 0

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        py = str(PYTHONW_EXE if PYTHONW_EXE.is_file() else (PYTHON_EXE if PYTHON_EXE.is_file() else Path(sys.executable)))
        env = os.environ.copy()
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        cmd = [
            py,
            "-u",
            str(GRABBER_SCRIPT),
            "--url",
            target_url,
            "--action",
            "none",
            "--non-interactive",
            "--regrab",
            "--no-sound",
            "--no-popup",
            "--status-file",
            str(STATUS_FILE),
        ]

        CREATE_NEW_PROCESS_GROUP = 0x00000200
        CREATE_NO_WINDOW = 0x08000000
        with AUTOSTART_LOG.open("a", encoding="utf-8") as log_f:
            subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_f,
                stderr=log_f,
                creationflags=CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW,
            )
        return 0
    except Exception:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        AUTOSTART_LOG.write_text(traceback.format_exc(), encoding="utf-8")
        return 1
    finally:
        if mutex:
            ctypes.windll.kernel32.CloseHandle(mutex)


if __name__ == "__main__":
    raise SystemExit(main())
