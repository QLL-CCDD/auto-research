#!/usr/bin/env python3
"""
Windows 声音提醒 + 非阻塞系统弹窗通知模块（纯标准库实现）。
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time

try:
    import winsound
except ImportError:
    winsound = None  # type: ignore[assignment]


def play_sound(kind: str = "info") -> None:
    """按事件类型播放不同音调的提示音，绝不阻塞主逻辑。"""
    if winsound is None or sys.platform != "win32":
        return

    def _run() -> None:
        try:
            if kind == "success":
                # 欢快三连升调：抢卡成功
                for freq, dur in [(784, 140), (988, 140), (1318, 260)]:
                    winsound.Beep(freq, dur)
                    time.sleep(0.04)
            elif kind == "alert":
                # 双低高警报音：需要人工登录或完成人机验证
                for freq, dur in [(523, 220), (440, 260), (523, 220)]:
                    winsound.Beep(freq, dur)
                    time.sleep(0.06)
            elif kind == "warn":
                winsound.Beep(660, 180)
            else:
                winsound.Beep(880, 120)
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


def show_popup(title: str, message: str, level: str = "info") -> None:
    """弹出置顶但不阻塞守护循环的 Windows 提示框。"""
    if sys.platform != "win32":
        return

    icon_map = {
        "success": 0x40,  # MB_ICONINFORMATION
        "info": 0x40,
        "warn": 0x30,     # MB_ICONWARNING
        "alert": 0x30,
        "error": 0x10,    # MB_ICONERROR
    }
    flags = icon_map.get(level, 0x40) | 0x00001000 | 0x00040000  # SYSTEMMODAL | TOPMOST

    def _run() -> None:
        try:
            ctypes.windll.user32.MessageBoxW(0, message, title, flags)
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


def notify(
    title: str,
    message: str,
    kind: str = "info",
    enable_sound: bool = True,
    enable_popup: bool = True,
) -> None:
    """统一通知入口：按配置触发声音和系统弹窗。"""
    if enable_sound:
        play_sound(kind)
    if enable_popup:
        show_popup(title, message, level=kind)
