#!/usr/bin/env python3
r"""
Zero-Dependency Colab GPU Remote Executor via Local CDP (`127.0.0.1:9222`)

配合 `colab_grabber.py` 守护进程使用：通过本机 CDP 接口直接向已连接的 Google Colab GPU (L4/A100/T4)
单元格注入 Python / Shell 脚本、触发执行并阻塞等待单元格跑完后读取输出（中途 0 LLM Token）。

用法：
  # 1) 查看当前 Colab GPU 连接状态
  python C:\Users\33539\Desktop\auto\offline-queue\colab_exec.py status

  # 2) 在 Colab Cell 0 执行一段单行命令并等待输出
  python C:\Users\33539\Desktop\auto\offline-queue\colab_exec.py exec "!nvidia-smi -L"

  # 3) 将本地完整 Python 实验脚本注入 Colab Cell 0 执行并等待完赛回传输出
  python C:\Users\33539\Desktop\auto\offline-queue\colab_exec.py run-file experiments\xxx\run_tier1.py --timeout 3600
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

_CELL0_LOCK_FILE = Path(__file__).resolve().parent / ".colab_cell0.lock"


@contextmanager
def _cell0_process_lock(wait_s: float = 90.0):
    """Serialize local processes accessing Colab Cell 0 so concurrent upload/probe calls never collide."""
    _CELL0_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + max(1.0, float(wait_s))
    fh = _CELL0_LOCK_FILE.open("a+b")
    locked = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("CELL_IN_USE (local process lock timeout)")
                time.sleep(0.2)
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            fh.close()
        except OSError:
            pass


def _open_colab_page(host: str = "127.0.0.1", port: int = 9222):
    # Both the repository and the Windows offline-queue mirror support module callers.
    here = Path(__file__).resolve().parent.parent
    for folder in (here / "colab_grabber", here / "colab-grabber"):
        if (folder / "cdp_client.py").is_file():
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
            break
    try:
        import cdp_client
    except ImportError as exc:
        raise RuntimeError("Missing colab_grabber/cdp_client.py or its dependencies") from exc
    targets = [
        t for t in cdp_client.list_targets(host, port)
        if t.get("type") == "page" and urlsplit(t.get("url") or "").hostname == "colab.research.google.com"
    ]
    if not targets:
        raise RuntimeError("未在 127.0.0.1:9222 找到已打开的 Google Colab 标签页")
    if len(targets) > 1:
        raise RuntimeError("多个 Colab 标签页，无法确定目标")
    return cdp_client.CDPPage(targets[0]["webSocketDebuggerUrl"], timeout=20.0)


def _run_code_in_cell0(code_str: str, timeout_s: int = 1800, poll_s: float = 3.0) -> tuple[int, str]:
    with _cell0_process_lock(wait_s=min(float(timeout_s), 90.0)):
        page = _open_colab_page()
        try:
            st = page.evaluate("window.__COLAB_GRABBER__ ? window.__COLAB_GRABBER__.inspect() : {state:'no_helper'}")
            if not isinstance(st, dict) or st.get("state") != "connected":
                raise RuntimeError(f"Colab 当前未处于已连接状态: {st}")

            code_json = json.dumps(code_str)
            set_ok = page.evaluate(
                f"""
                (() => {{
                  const nb = window.colab && window.colab.global && window.colab.global.notebook;
                  const cells = nb && (nb.getCells ? nb.getCells() : nb.cells);
                  if (!cells || !cells.length) return 'NO_CELL';
                  const c0 = cells[0];
                  const dom = document.querySelector('.cell.code');
                  if (!dom || document.querySelector('.cell') !== dom || !c0.setText) return 'NO_CODE_CELL';
                  if (dom.classList.contains('running') || dom.classList.contains('pending') ||
                      c0.isRunning?.() || c0.isPending?.()) return 'CELL_IN_USE';
                  if (c0.clearOutputs) c0.clearOutputs();
                  c0.setText({code_json});
                  return window.__COLAB_GRABBER__.runCellsByIndex([0])?.ok ? 'OK' : 'NOT_STARTED';
                }})()
                """
            )
            if set_ok != "OK":
                raise RuntimeError(f"设置 Colab Cell 0 代码失败: {set_ok}")

            time.sleep(1.5)

            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout_s:
                running = page.evaluate(
                    """
                    (() => {
                      const c0 = document.querySelector('.cell.code');
                      if (!c0) return -1;
                      const nb = window.colab.global.notebook;
                      const cell = (nb.getCells ? nb.getCells() : nb.cells)[0];
                      if (cell?.isRunning?.() || cell?.isPending?.()) return 1;
                      if (c0.classList.contains('running') || c0.classList.contains('pending')) return 1;
                      return 0;
                    })()
                    """
                )
                if running == -1:
                    raise RuntimeError("Colab Cell 0 disappeared")
                if not running:
                    break
                time.sleep(max(1.5, poll_s))
            else:
                return 3, f"COLAB_EXEC_TIMEOUT after {timeout_s}s"

            read_js = """
                (() => {
                  const nb = window.colab.global.notebook;
                  const cells = nb.getCells ? nb.getCells() : nb.cells;
                  const c0 = cells && cells[0];
                  // Prefer structured model outputs (immune to DOM clipping & stdout traceback false-positives)
                  try {
                    const outs = c0.model && c0.model.outputs ? c0.model.outputs : null;
                    const recent = outs?.mostRecent?.();
                    const obj = recent && outs.getOutput(recent);
                    const items = obj?.items || obj?.outputItems || outs;
                    const flushed = obj && typeof obj.flushed === 'boolean' ? obj.flushed : true;
                    if (items && items.length) {
                      const chunks = [];
                      let hasErr = false;
                      for (const o of items) {
                        if (o && (o.output_type === 'error' || o.ename)) hasErr = true;
                        const text = o.text ?? o.data?.['text/plain'];
                        if (text != null) chunks.push(Array.isArray(text) ? text.join('') : String(text));
                        else if (o.ename) chunks.push(`${o.ename}: ${o.evalue}\\n${(o.traceback||[]).join('\\n')}`);
                      }
                      if (chunks.length || hasErr) {
                        return {text: chunks.join(''), hasError: hasErr, source: 'model', flushed};
                      }
                    }
                  } catch (_) {}
                  const domCell = document.querySelector('.cell.code');
                  const outEl = domCell && domCell.querySelector('.output_area, .output');
                  return {text: outEl ? outEl.innerText : '', hasError: false, source: 'dom', flushed: true};
                })()
            """
            raw_out = page.evaluate(read_js)
            # Guard against rare IOPub stream flush lag right as isRunning() flips to false.
            if isinstance(raw_out, dict):
                for _ in range(2):
                    if (raw_out.get("text") or raw_out.get("hasError")) and raw_out.get("flushed", True):
                        break
                    time.sleep(0.2)
                    nxt = page.evaluate(read_js)
                    if isinstance(nxt, dict):
                        raw_out = nxt
                output = str(raw_out.get("text") or "").strip()
                source = str(raw_out.get("source") or "dom")
                if source == "model":
                    has_cell_err = bool(raw_out.get("hasError"))
                else:
                    has_cell_err = any(
                        ln.startswith("Traceback (most recent call last)")
                        for ln in output.splitlines()
                        if not ln.startswith(("__COLAB_PROBE__", "__COLAB_PROBE_BEGIN__"))
                    )
            else:
                output = str(raw_out or "").strip()
                has_cell_err = any(
                    ln.startswith("Traceback (most recent call last)")
                    for ln in output.splitlines()
                    if not ln.startswith(("__COLAB_PROBE__", "__COLAB_PROBE_BEGIN__"))
                )
            return (1 if has_cell_err else 0), output
        finally:
            page.close()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="通过本机 CDP 127.0.0.1:9222 零 Token 调用已连接 Colab GPU")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="查看当前 Colab GPU 运行时状态")

    pe = sub.add_parser("exec", help="在 Cell 0 执行代码字符串并等待输出")
    pe.add_argument("code", help="Python 或 !shell 代码字符串")
    pe.add_argument("--timeout", type=int, default=600)

    pf = sub.add_parser("run-file", help="读取本地 .py 文件注入 Cell 0 执行并等待完赛输出")
    pf.add_argument("path", help="本地 Python 脚本路径")
    pf.add_argument("--timeout", type=int, default=3600)

    args = p.parse_args(argv)
    import os
    if args.cmd != "status" and os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        p.error("remote execution requires AUTO_RESEARCH_MODE=explore")
    if args.cmd == "status":
        page = _open_colab_page()
        try:
            info = page.evaluate(
                """
                (() => {
                  const nm = window.colab.global.notebook.notebookModel;
                  const dom = window.__COLAB_GRABBER__ ? window.__COLAB_GRABBER__.inspect() : {};
                  return {
                    accelerator: String(nm.getAccelerator() || 'CPU'),
                    model: String(nm.getAcceleratorModel() || ''),
                    state: dom.state,
                    runtime_info: dom.connectText || dom.detail || ''
                  };
                })()
                """
            )
            print(json.dumps(info, ensure_ascii=False, indent=2))
            return 0
        finally:
            page.close()

    if args.cmd == "exec":
        rc, out = _run_code_in_cell0(args.code, timeout_s=args.timeout)
        print(out)
        return rc

    if args.cmd == "run-file":
        code_str = Path(args.path).read_text(encoding="utf-8")
        rc, out = _run_code_in_cell0(code_str, timeout_s=args.timeout, poll_s=10.0)
        print(out)
        return rc

    return 1


if __name__ == "__main__":
    sys.exit(main())
