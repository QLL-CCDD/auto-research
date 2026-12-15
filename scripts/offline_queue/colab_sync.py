#!/usr/bin/env python3
"""Colab L4 远程部署、后台运行与定期断点拉回工具（基于本机 CDP 127.0.0.1:9222）"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, r"C:\Users\33539\Desktop\auto\colab-grabber")


def _open_page(host: str = "127.0.0.1", port: int = 9222):
    import cdp_client  # noqa: E402
    targets = [
        t for t in cdp_client.list_targets(host, port)
        if t.get("type") == "page" and "colab.research.google.com" in (t.get("url") or "")
    ]
    if not targets:
        raise RuntimeError("未找到 127.0.0.1:9222 上的 Google Colab 页面")
    return cdp_client.CDPPage(targets[0]["webSocketDebuggerUrl"], timeout=20.0)


def read_outputs(host: str = "127.0.0.1", port: int = 9222) -> list[str]:
    outs: list[str] = []
    try:
        p0 = _open_page(host, port)
        try:
            txt0 = p0.evaluate(
                """(() => {
                  const nb = window.colab && window.colab.global && window.colab.global.notebook;
                  const cells = nb && (nb.getCells ? nb.getCells() : nb.cells) || [];
                  const c0 = cells[0];
                  if (!c0 || !c0.model || !c0.model.outputs) return '';
                  const mo = c0.model.outputs;
                  const id = mo.mostRecent ? mo.mostRecent() : null;
                  const outObj = (id && mo.getOutput) ? mo.getOutput(id) : null;
                  if (!outObj) return '';
                  const items = outObj.items || outObj.outputItems || [];
                  const chunks = [];
                  for (const o of items) {
                    if (!o) continue;
                    const t = o.text !== undefined ? o.text : (o.data && o.data['text/plain']);
                    if (t !== undefined) chunks.push(Array.isArray(t) ? t.join('') : String(t));
                    else if (o.ename) chunks.push(o.ename + ': ' + (o.evalue || '') + '\\n' + (Array.isArray(o.traceback) ? o.traceback.join('\\n') : ''));
                    else {
                      try { chunks.push(JSON.stringify(o)); } catch(_) {}
                    }
                  }
                  if (!chunks.length) {
                    try { return JSON.stringify(Object.keys(outObj)) + ' :: ' + JSON.stringify(outObj).slice(0, 600); } catch(_) {}
                  }
                  return chunks.join('');
                })()"""
            )
            if txt0 and str(txt0).strip():
                outs.append(str(txt0).strip())
        finally:
            p0.close()
    except Exception:
        pass
    return outs


def run_cell0(code_str: str, timeout_s: int = 120) -> str:
    page = _open_page()
    try:
        st = page.evaluate("window.__COLAB_GRABBER__ ? window.__COLAB_GRABBER__.inspect() : {}")
        if not isinstance(st, dict) or st.get("state") != "connected":
            raise RuntimeError(f"Colab 未连接: {st}")
        code_json = json.dumps(code_str)
        set_ok = page.evaluate(
            f"""(() => {{
              const nb = window.colab && window.colab.global && window.colab.global.notebook;
              const cells = nb && (nb.getCells ? nb.getCells() : nb.cells);
              if (!cells || !cells.length) return 'NO_CELL';
              const c0 = cells[0];
              if (c0.clearOutputs) c0.clearOutputs();
              c0.setText({code_json});
              return 'OK';
            }})()"""
        )
        if set_ok != "OK":
            raise RuntimeError(f"设置 Cell 0 失败: {set_ok}")
        page.evaluate("window.__COLAB_GRABBER__.runCellsByIndex([0])")
        time.sleep(1.8)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            running = page.evaluate(
                """(() => {
                  const nb = window.colab && window.colab.global && window.colab.global.notebook;
                  const cells = nb && (nb.getCells ? nb.getCells() : nb.cells) || [];
                  const c0 = cells[0];
                  if (!c0) return 0;
                  return ((c0.isRunning && c0.isRunning()) || (c0.isPending && c0.isPending())) ? 1 : 0;
                })()"""
            )
            if not running:
                break
            time.sleep(1.0)
        else:
            raise TimeoutError(f"Cell 0 超时 ({timeout_s}s)")
        time.sleep(0.6)
        outs = read_outputs()
        return "\n---\n".join(outs)
    finally:
        page.close()


def cmd_inspect(_args: argparse.Namespace) -> int:
    page = _open_page()
    try:
        info = page.evaluate(
            """(() => {
              const nm = window.colab.global.notebook.notebookModel;
              const dom = window.__COLAB_GRABBER__ ? window.__COLAB_GRABBER__.inspect() : {};
              return {
                accelerator: String(nm.getAccelerator() || 'CPU'),
                model: String(nm.getAcceleratorModel() || ''),
                state: dom.state,
                running_cells: dom.running_cells,
                runtime_info: dom.connectText || dom.detail || ''
              };
            })()"""
        )
    finally:
        page.close()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    outs = read_outputs()
    if outs:
        print("=== OUTPUTFRAMES ===")
        for o in outs:
            print(o[:1500])
    return 0


def cmd_exec(args: argparse.Namespace) -> int:
    out = run_cell0(args.code, timeout_s=args.timeout)
    print(out)
    return 0


def cmd_upload(args: argparse.Namespace) -> int:
    raw = Path(args.local_path).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    chunk_size = 45000
    chunks = [b64[i : i + chunk_size] for i in range(0, len(b64), chunk_size)]
    remote = args.remote_path
    code_lines = [
        "import base64, pathlib",
        f"p = pathlib.Path({remote!r})",
        "p.parent.mkdir(parents=True, exist_ok=True)",
        f"b64 = {chunks[0]!r}",
        "p.write_bytes(base64.b64decode(b64))",
        "print('CHUNK 1 OK', p.stat().st_size)",
    ]
    out = run_cell0("\n".join(code_lines), timeout_s=60)
    for idx, ch in enumerate(chunks[1:], start=2):
        code_lines = [
            "import base64, pathlib",
            f"p = pathlib.Path({remote!r})",
            f"with open(p, 'ab') as f: f.write(base64.b64decode({ch!r}))",
            f"print('CHUNK {idx} OK', p.stat().st_size)",
        ]
        out = run_cell0("\n".join(code_lines), timeout_s=60)
    print(f"UPLOADED {args.local_path} -> {remote} ({len(raw)} bytes) | {out}")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    remote = args.remote_path
    code = (
        "import base64, pathlib\n"
        f"p = pathlib.Path({remote!r})\n"
        "if not p.exists():\n"
        "    print('PULL_MISSING')\n"
        "else:\n"
        "    b = base64.b64encode(p.read_bytes()).decode('ascii')\n"
        "    print('PULL_BEGIN')\n"
        "    for i in range(0, len(b), 4000):\n"
        "        print(b[i:i+4000])\n"
        "    print('PULL_END')\n"
    )
    out = run_cell0(code, timeout_s=60)
    if "PULL_MISSING" in out:
        print(f"MISSING: {remote}")
        return 2
    if "PULL_BEGIN" not in out or "PULL_END" not in out:
        print(f"PULL_ERR: {out[:500]}")
        return 1
    body = out.split("PULL_BEGIN", 1)[1].split("PULL_END", 1)[0]
    b64 = "".join(body.split())
    data = base64.b64decode(b64)
    dst = Path(args.local_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dst)
    print(f"PULLED {remote} -> {dst} ({len(data)} bytes)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect")
    pe = sub.add_parser("exec")
    pe.add_argument("code")
    pe.add_argument("--timeout", type=int, default=120)
    pu = sub.add_parser("upload")
    pu.add_argument("local_path")
    pu.add_argument("remote_path")
    pp = sub.add_parser("pull")
    pp.add_argument("remote_path")
    pp.add_argument("local_path")
    args = ap.parse_args()
    if args.cmd != "inspect" and os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        ap.error("remote operations require AUTO_RESEARCH_MODE=explore")
    return {"inspect": cmd_inspect, "exec": cmd_exec, "upload": cmd_upload, "pull": cmd_pull}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
