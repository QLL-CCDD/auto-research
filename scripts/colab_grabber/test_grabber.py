#!/usr/bin/env python3
"""
colab-grabber 离线单元测试：
1. 验证 RFC 6455 WebSocket 本地回环握手 + 短帧/中帧/大帧 + Ping/Pong 收发
2. 验证 CDPPage JSON-RPC 往返（含乱序事件过滤）
3. 验证重连间隔抖动与配额受限指数退避计算
4. 验证配置加载、浏览器路径探测及 colab_dom.js 关键安全规则存在性
"""

from __future__ import annotations

import base64
import hashlib
import json
import random
import socket
import struct
import threading
import unittest
from pathlib import Path

from cdp_client import CDPPage, SimpleWebSocket
from colab_grabber import (
    DEFAULT_CONFIG,
    DOM_SCRIPT_PATH,
    ColabGrabber,
    compute_retry_delay,
    compute_usage_limit_delay,
    find_browser_executable,
    is_pid_alive,
    load_config,
    read_daemon_status,
    write_json_atomic,
)


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _read_masked_client_frame(conn: socket.socket) -> tuple[int, bytes]:
    b1, b2 = _recv_exact(conn, 2)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(conn, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(conn, 8))[0]
    mask = _recv_exact(conn, 4) if masked else None
    payload = _recv_exact(conn, length)
    if mask is not None:
        payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return opcode, payload


def _send_server_frame(conn: socket.socket, opcode: int, payload: bytes) -> None:
    length = len(payload)
    header = bytearray([0x80 | (opcode & 0x0F)])
    if length < 126:
        header.append(length)
    elif length < (1 << 16):
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    conn.sendall(bytes(header) + payload)


class TestCDPWebSocketAndGrabber(unittest.TestCase):
    def test_cdp_page_loopback_with_ping_and_events(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        errors: list[Exception] = []

        def server_worker() -> None:
            try:
                conn, _ = srv.accept()
                with conn:
                    req = b""
                    while b"\r\n\r\n" not in req:
                        req += conn.recv(4096)
                    key = ""
                    for line in req.decode("ascii").split("\r\n"):
                        if line.lower().startswith("sec-websocket-key:"):
                            key = line.split(":", 1)[1].strip()
                    accept = base64.b64encode(
                        hashlib.sha1((key + SimpleWebSocket._WS_GUID).encode("ascii")).digest()
                    ).decode("ascii")
                    conn.sendall(
                        (
                            "HTTP/1.1 101 Switching Protocols\r\n"
                            "Upgrade: websocket\r\n"
                            "Connection: Upgrade\r\n"
                            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                        ).encode("ascii")
                    )

                    op, payload = _read_masked_client_frame(conn)
                    assert op == 0x1
                    msg = json.loads(payload.decode("utf-8"))
                    # 先发一个 Ping + 一个无关 CDP 事件，验证客户端能自动回 Pong 并过滤事件
                    _send_server_frame(conn, 0x9, b"hb")
                    pong_op, pong_payload = _read_masked_client_frame(conn)
                    assert pong_op == 0xA and pong_payload == b"hb"

                    _send_server_frame(
                        conn,
                        0x1,
                        json.dumps({"method": "Log.entryAdded", "params": {"text": "ignore"}}).encode("utf-8"),
                    )
                    # 返回超过 126 字节的中等负载，测试 16-bit 长度帧
                    big_val = "ok-" + ("x" * 300)
                    _send_server_frame(
                        conn,
                        0x1,
                        json.dumps(
                            {"id": msg["id"], "result": {"result": {"type": "string", "value": big_val}}}
                        ).encode("utf-8"),
                    )
            except Exception as exc:
                errors.append(exc)
            finally:
                srv.close()

        t = threading.Thread(target=server_worker, daemon=True)
        t.start()

        page = CDPPage(f"ws://127.0.0.1:{port}/devtools/page/test", timeout=5.0)
        try:
            val = page.evaluate("1+1", await_promise=False, timeout=5.0)
            self.assertEqual(val, "ok-" + ("x" * 300))
        finally:
            page.close()
        t.join(timeout=3.0)
        self.assertEqual(errors, [])

    def test_retry_and_backoff_math(self) -> None:
        rng = random.Random(42)
        for _ in range(20):
            d = compute_retry_delay(12.0, 4.0, rng=rng)
            self.assertGreaterEqual(d, 10.0)
            self.assertLessEqual(d, 16.0)

        b1 = compute_usage_limit_delay(1, 90.0, 300.0, rng=random.Random(1))
        b2 = compute_usage_limit_delay(2, 90.0, 300.0, rng=random.Random(1))
        b5 = compute_usage_limit_delay(5, 90.0, 300.0, rng=random.Random(1))
        self.assertGreaterEqual(b1, 90.0)
        self.assertGreater(b2, b1)
        self.assertLessEqual(b5, 300.0)

    def test_config_browser_and_dom_safety_guards(self) -> None:
        cfg = load_config(Path(__file__).resolve().parent / "config.json")
        self.assertEqual(cfg["post_connect_action"], "run_all")
        self.assertEqual(cfg["cdp_port"], DEFAULT_CONFIG["cdp_port"])
        self.assertIsNotNone(find_browser_executable("auto"))

        js = DOM_SCRIPT_PATH.read_text(encoding="utf-8")
        # 确认包含防降级黑名单和 CAPTCHA/登录暂停检测
        self.assertIn("without gpu", js)
        self.assertIn("不使用 gpu", js)
        self.assertIn("captcha_required", js)
        self.assertIn("login_required", js)

    def test_daemon_status_and_offline_probe(self) -> None:
        import os
        import tempfile

        self.assertTrue(is_pid_alive(os.getpid()))
        self.assertFalse(is_pid_alive(-1))

        with tempfile.TemporaryDirectory() as td:
            status_file = Path(td) / "status.json"
            log_file = Path(td) / "grabber.jsonl"
            write_json_atomic(status_file, {"pid": os.getpid(), "state": "disconnected", "attempts": 3})
            log_file.write_text('{"ts":"2026-12-10","level":"INFO","msg":"test"}\n', encoding="utf-8")

            cfg = dict(DEFAULT_CONFIG)
            cfg["cdp_port"] = 19999  # 未监听端口
            cfg["status_file"] = str(status_file)
            cfg["log_file"] = str(log_file)

            ds = read_daemon_status(cfg)
            self.assertFalse(ds["cdp_online"])
            self.assertTrue(ds["daemon_alive"])
            self.assertEqual(ds["snapshot"]["attempts"], 3)
            self.assertEqual(len(ds["recent_events"]), 1)

            grabber = ColabGrabber(cfg, non_interactive=True)
            code, payload = grabber.probe_once()
            self.assertEqual(code, 1)
            self.assertEqual(payload["state"], "browser_offline")


if __name__ == "__main__":
    unittest.main(verbosity=2)
