#!/usr/bin/env python3
"""
零第三方依赖的 Chrome DevTools Protocol (CDP) 客户端。
基于 Python 标准库实现 HTTP 目标发现与 RFC 6455 WebSocket 通信，
用于与本机 Chrome / Edge 浏览器窗口直接交互。
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional


class CDPError(RuntimeError):
    """CDP 通信或远端执行异常。"""


class SimpleWebSocket:
    """基于标准库 socket 的轻量 RFC 6455 WebSocket 客户端（仅用于本机 CDP）。"""

    _WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    def __init__(self, ws_url: str, timeout: float = 15.0) -> None:
        self.ws_url = ws_url
        self.timeout = timeout
        self._sock: Optional[socket.socket] = None
        self._buf = bytearray()
        self._connect()

    def _connect(self) -> None:
        parsed = urllib.parse.urlparse(self.ws_url)
        if parsed.scheme != "ws":
            raise CDPError(f"仅支持 ws:// 本机 CDP 地址，收到: {self.ws_url}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path += f"?{parsed.query}"

        sock = socket.create_connection((host, port), timeout=self.timeout)
        sock.settimeout(self.timeout)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n"
            f"\r\n"
        )
        sock.sendall(req.encode("ascii"))

        header_data = bytearray()
        while b"\r\n\r\n" not in header_data:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise CDPError("CDP WebSocket 握手被远端关闭")
            header_data.extend(chunk)

        sep = header_data.index(b"\r\n\r\n")
        raw_headers = header_data[:sep].decode("iso-8859-1", errors="replace")
        rest = header_data[sep + 4 :]
        if rest:
            self._buf.extend(rest)

        lines = raw_headers.split("\r\n")
        if not lines or " 101 " not in lines[0]:
            sock.close()
            raise CDPError(f"CDP WebSocket 握手失败: {lines[0] if lines else '空响应'}")

        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        expected_accept = base64.b64encode(
            hashlib.sha1((key + self._WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        if headers.get("sec-websocket-accept") != expected_accept:
            sock.close()
            raise CDPError("CDP WebSocket 握手校验值不匹配")

        self._sock = sock

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._send_frame(0x8, b"")
            except Exception:
                pass
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise CDPError("CDP WebSocket 连接已断开")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    @staticmethod
    def encode_client_frame(opcode: int, payload: bytes, mask_key: Optional[bytes] = None) -> bytes:
        """编码客户端发送帧（RFC 6455 要求客户端帧必须掩码）。"""
        mask = mask_key if mask_key is not None else os.urandom(4)
        length = len(payload)
        header = bytearray()
        header.append(0x80 | (opcode & 0x0F))
        if length < 126:
            header.append(0x80 | length)
        elif length < (1 << 16):
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        return bytes(header) + masked

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._sock is None:
            raise CDPError("WebSocket 尚未连接")
        self._sock.sendall(self.encode_client_frame(opcode, payload))

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def recv_text(self, timeout: Optional[float] = None) -> str:
        if self._sock is None:
            raise CDPError("WebSocket 尚未连接")
        old_timeout = self._sock.gettimeout()
        if timeout is not None:
            self._sock.settimeout(timeout)
        try:
            fragments: List[bytes] = []
            while True:
                b1, b2 = self._recv_exact(2)
                fin = bool(b1 & 0x80)
                opcode = b1 & 0x0F
                masked = bool(b2 & 0x80)
                length = b2 & 0x7F
                if length == 126:
                    length = struct.unpack("!H", self._recv_exact(2))[0]
                elif length == 127:
                    length = struct.unpack("!Q", self._recv_exact(8))[0]
                mask_key = self._recv_exact(4) if masked else None
                payload = self._recv_exact(length) if length else b""
                if mask_key is not None:
                    payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

                if opcode == 0x9:  # Ping -> 回复 Pong
                    self._send_frame(0xA, payload)
                    continue
                if opcode == 0xA:  # Pong -> 忽略
                    continue
                if opcode == 0x8:  # Close
                    raise CDPError("远端关闭了 CDP WebSocket 连接")
                if opcode in (0x1, 0x2, 0x0):
                    fragments.append(payload)
                    if fin:
                        return b"".join(fragments).decode("utf-8", errors="replace")
        finally:
            if self._sock is not None and timeout is not None:
                self._sock.settimeout(old_timeout)


def _http_json(url: str, method: str = "GET", timeout: float = 5.0) -> Any:
    req = urllib.request.Request(url, method=method)
    # 避免系统 HTTP 代理劫持 127.0.0.1 本机 CDP 请求
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def is_cdp_ready(host: str = "127.0.0.1", port: int = 9222, timeout: float = 2.0) -> bool:
    try:
        data = _http_json(f"http://{host}:{port}/json/version", timeout=timeout)
        return isinstance(data, dict) and "webSocketDebuggerUrl" in data
    except Exception:
        return False


def list_targets(host: str = "127.0.0.1", port: int = 9222, timeout: float = 5.0) -> List[Dict[str, Any]]:
    data = _http_json(f"http://{host}:{port}/json/list", timeout=timeout)
    return data if isinstance(data, list) else []


def open_new_tab(url: str, host: str = "127.0.0.1", port: int = 9222, timeout: float = 8.0) -> Dict[str, Any]:
    encoded = urllib.parse.quote(url, safe=":/?&=#%+~,-_.")
    endpoint = f"http://{host}:{port}/json/new?{encoded}"
    # 新版 Chrome 要求 PUT /json/new，旧版支持 GET，这里自动兼容
    try:
        return _http_json(endpoint, method="PUT", timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code in (405, 400):
            return _http_json(endpoint, method="GET", timeout=timeout)
        raise


def activate_tab(target_id: str, host: str = "127.0.0.1", port: int = 9222, timeout: float = 5.0) -> None:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{host}:{port}/json/activate/{target_id}", timeout=timeout):
            pass
    except Exception:
        pass


class CDPPage:
    """面向单个浏览器标签页的 CDP 会话封装。"""

    def __init__(self, ws_url: str, timeout: float = 20.0) -> None:
        self.ws_url = ws_url
        self.timeout = timeout
        self._ws = SimpleWebSocket(ws_url, timeout=timeout)
        self._msg_id = 0

    def close(self) -> None:
        self._ws.close()

    def send(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None) -> Dict[str, Any]:
        self._msg_id += 1
        req_id = self._msg_id
        payload = {"id": req_id, "method": method, "params": params or {}}
        self._ws.send_text(json.dumps(payload))

        deadline = time.monotonic() + (timeout or self.timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CDPError(f"CDP 命令超时: {method}")
            raw = self._ws.recv_text(timeout=remaining)
            msg = json.loads(raw)
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise CDPError(f"CDP {method} 返回错误: {msg['error']}")
                return msg.get("result", {})
            # 忽略无关事件消息，继续等待匹配 id 的响应

    def evaluate(self, expression: str, await_promise: bool = True, timeout: float = 20.0) -> Any:
        result = self.send(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
                "userGesture": True,
            },
            timeout=timeout,
        )
        if "exceptionDetails" in result:
            details = result["exceptionDetails"]
            desc = (
                details.get("exception", {}).get("description")
                or details.get("text")
                or str(details)
            )
            raise CDPError(f"页面 JS 执行异常: {desc}")
        return result.get("result", {}).get("value")

    def navigate(self, url: str) -> None:
        self.send("Page.enable")
        self.send("Page.navigate", {"url": url})

    def bring_to_front(self) -> None:
        try:
            self.send("Page.bringToFront")
        except Exception:
            pass

    def press_shortcut(self, key: str, code: str, windows_vk: int, ctrl: bool = False, shift: bool = False, alt: bool = False) -> None:
        """通过 CDP Input.dispatchKeyEvent 发送组合快捷键（如 Ctrl+F9 / Ctrl+Enter）。"""
        modifiers = (2 if ctrl else 0) | (8 if shift else 0) | (1 if alt else 0)
        if ctrl:
            self.send(
                "Input.dispatchKeyEvent",
                {
                    "type": "rawKeyDown",
                    "key": "Control",
                    "code": "ControlLeft",
                    "windowsVirtualKeyCode": 17,
                    "nativeVirtualKeyCode": 17,
                    "modifiers": modifiers,
                },
            )
        self.send(
            "Input.dispatchKeyEvent",
            {
                "type": "rawKeyDown",
                "key": key,
                "code": code,
                "windowsVirtualKeyCode": windows_vk,
                "nativeVirtualKeyCode": windows_vk,
                "modifiers": modifiers,
            },
        )
        self.send(
            "Input.dispatchKeyEvent",
            {
                "type": "keyUp",
                "key": key,
                "code": code,
                "windowsVirtualKeyCode": windows_vk,
                "nativeVirtualKeyCode": windows_vk,
                "modifiers": modifiers,
            },
        )
        if ctrl:
            self.send(
                "Input.dispatchKeyEvent",
                {
                    "type": "keyUp",
                    "key": "Control",
                    "code": "ControlLeft",
                    "windowsVirtualKeyCode": 17,
                    "nativeVirtualKeyCode": 17,
                    "modifiers": 0,
                },
            )
