"""One-shot local A2R evidence reader. No writes, dispatch, polling or review decisions."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import sys
import json
import os
from uuid import UUID

from controller_paths import find_repo_root, runtime_root

M = runtime_root(Path(__file__).resolve().parent)
D = M.parent
H = find_repo_root(Path(__file__).resolve().parent) / "docs/handoff/a2r_solvers"
CODES = ("DIS", "PRE", "CPL", "DAM", "BUD")
VERSION = re.compile(r"v(\d+)(?:[_-].+)?")
MAX_BYTES = 2 * 1024 * 1024


def local(path):
    p = path.resolve(strict=True)
    if not any(p.is_relative_to(root.resolve()) for root in (D, H)):
        raise ValueError("限本机五线开发区和交接文档，其他原件走原路径核实")
    if not p.is_file() or p.suffix.lower() not in {".md", ".txt", ".csv", ".tsv", ".log", ".json", ".jsonl"}:
        raise ValueError("仅可读文本材料")
    return p


def read_text(path):
    p = local(path)
    before = p.stat()
    with p.open("rb") as src:
        data = src.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("大文件需原脚本定向提取")
    after = p.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or len(data) != before.st_size:
        raise ValueError("读取时发生变化，按原件重核")
    return data.decode("utf-8-sig"), sha256(data).hexdigest()


def label(p):
    for tag, root in (("D", D), ("H", H)):
        if p.absolute().is_relative_to(root):
            return tag + "/" + p.absolute().relative_to(root).as_posix()
    return str(p)


def pack(paths, budget, offset=0, section=None):
    """Limit body text only. Always enumerate sources and flag every incomplete read."""
    seen = {}
    previous = None
    status = 0
    for n, p in enumerate(paths, 1):
        try:
            raw, digest = read_text(p)
            if section:
                start = re.search(r"^## " + re.escape(section) + r"[ \t]*\r?$", raw, re.M)
                if not start:
                    raise ValueError("未找到指定二级标题")
                raw = re.split(r"(?m)^#{1,2} ", raw[start.end():], maxsplit=1)[0]
                raw = start.group(0) + raw
            prefix = f"[{n}] {label(p)} sha256={digest[:16]}"
            if digest in seen:
                print(prefix, f"逐字同 [{seen[digest]}]，沿用其显示范围")
                continue
            seen[digest] = n
            # Only reference a fully displayed, literal prefix. Never hide a
            # changed number or an extra line, including retention annotations.
            if previous and not offset:
                ref, body = previous
                if raw.strip() and body.startswith(raw) and len(raw) < len(body):
                    print(prefix, f"全文等于 [{ref}] 前 {len(raw)} 字符，无其末尾 {len(body)-len(raw)} 字符")
                    continue
            if offset:
                print("仅续读片段，前段须另核")
            if offset > len(raw):
                raise ValueError("偏移超出当前内容")
            end = min(len(raw), offset + budget)
            print(prefix, f"字符 {offset}:{end}/{len(raw)}", "仅指定章节" if section else "")
            if end > offset:
                print(raw[offset:end])
            budget -= end - offset
            if end < len(raw):
                print(f"未展示完，单读此文件 --offset {end}，核对同一摘要后续读")
                status = max(status, 2)
            if not raw.strip():
                raise ValueError("文件或章节为空，待核")
            if end == len(raw) and not offset:
                previous = n, raw
        except (OSError, ValueError) as exc:
            print(f"[{n}] 待核 {label(p)} {exc}")
            status = 3
    return status


def lane_files(code, version):
    root = D / ("A2R-" + code)
    if version:
        if not VERSION.fullmatch(version) or "/" in version or "\\" in version or ":" in version:
            raise ValueError("无效版本")
        versions = [version]
    else:
        pairs = [(int(m[1]), p.name) for p in root.iterdir()
                 if p.is_dir() and (m := VERSION.fullmatch(p.name))]
        if not pairs:
            raise ValueError("未找到版本")
        latest = max(n for n, _ in pairs)
        versions = sorted(v for n, v in pairs if n == latest)
    print(code, "、".join(versions), "仅证据定位，去留按原停令；在途缺件不得判完成")
    for v in versions:
        yield root / v / "progress.md"
        yield root / v / "brief.md"
        yield H / "records" / f"{code}-{v}.md"


def due(codes):
    import pulse
    status = 0
    print("仅原 review_due 标题索引。更正、归档、已核后变化与未决项仍按原程序逐项查。")
    for code in codes:
        try:
            versions = pulse.outstanding(code)
            print(code, "review_due=" + versions, pulse.AUTO_HOLD.get(code, ""))
            if versions == "-":
                continue
            for v in versions.split(","):
                p = H / "records" / f"{code}-{v}.md"
                try:
                    data, digest = read_text(p)
                    title = next((line.strip() for line in data.splitlines() if line.strip()), "")
                    if not title:
                        raise ValueError("空报告")
                    print(f"{code}-{v}", digest[:16], title[:80] + ("…" if len(title) > 80 else ""))
                except (OSError, ValueError) as exc:
                    print(code, v, "待核", exc)
                    status = 3
        except (OSError, ValueError, KeyError) as exc:
            print(code, "待核", exc)
            status = 3
    return status


def validate_control(b, g, obs, timer, expected):
    if b["state"] != "active" or g["state"] != "active" or obs["state"] != "bound":
        raise ValueError("交接中或非有效绑定")
    if any(b[k] != g[k] for k in ("heartbeat", "controller", "generation")):
        raise ValueError("研究映射代次、负责人或心跳冲突")
    if any(obs[k] != g[k] for k in ("batch", "controller", "generation", "observer")):
        raise ValueError("监察映射冲突")
    ids = {code: owner["id"] for code, owner in b["lanes"].items()}
    if set(ids) != set(CODES) or ids != g["lanes"]:
        raise ValueError("研究窗映射冲突")
    roles = dict(HUB=g["controller"], OBS=g["observer"], **ids)
    if len({UUID(x) for x in roles.values()}) != len(roles):
        raise ValueError("角色复用同一窗口")
    if (timer["id"] != b["heartbeat"] or timer["target_thread_id"] != g["controller"]
            or timer["kind"] != "heartbeat" or timer["status"] != expected
            or timer["rrule"] != "FREQ=HOURLY;INTERVAL=1;BYMINUTE=8"):
        raise ValueError("小时心跳 ID、频率、目标或状态与预期不符")
    return roles


def control(expected):
    import tomllib
    root = M / "renewal_20261219"
    paths = [M / "bindings.json", root / "generation.json", root / "observer.json"]
    data = [p.read_bytes() for p in paths]
    b, g, obs = map(json.loads, data)
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    timer_path = home / "automations" / str(UUID(b["heartbeat"])) / "automation.toml"
    raw = timer_path.read_bytes()
    timer = tomllib.loads(raw.decode("utf-8-sig"))
    roles = validate_control(b, g, obs, timer, expected)
    transfer = root / "transfer.md"
    log = transfer.read_bytes()
    last = log.decode("utf-8-sig").strip().split("\n")[-1]
    if g["controller"] not in last or g["generation"] not in last:
        raise ValueError("transfer 末行需人工核对，未包含当前负责人和代次")
    if timer_path.read_bytes() != raw or log != transfer.read_bytes() or any(
            p.read_bytes() != v for p, v in zip(paths, data)):
        raise ValueError("读取期间交接记录变化")
    print(g["batch"], g["generation"], "三表一致，小时心跳配置", expected)
    print(" ".join(f"{k}={v}" for k, v in roles.items()))
    print("监察", obs.get("event", "待核"), obs.get("event_status", "待核"))
    print("transfer 末行", last[:240], "…" if len(last) > 240 else "")
    print("仅静态核对。仍须核最新停令、交接原文、真实到达、原生状态、登记及实物。")
    core_status()
    return 0


def core_status(detail=False):
    from core_checkpoint import show
    from pulse import LANES, AUTO_HOLD
    return show(LANES.keys() - AUTO_HOLD.keys(), detail)


def active_lane_hint(code):
    from pulse import AUTO_HOLD
    if code not in AUTO_HOLD:
        from core_checkpoint import reminder
        reminder()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    lane = sub.add_parser("lane")
    lane.add_argument("code", choices=CODES)
    lane.add_argument("versions", nargs="*")
    read = sub.add_parser("read")
    read.add_argument("paths", nargs="+", type=Path)
    read.add_argument("--offset", type=int, default=0)
    read.add_argument("--section", help="exact level-two Markdown heading")
    for cmd in (read, lane):
        cmd.add_argument("--chars", type=int, default=4000 if cmd is lane else 3200)
    review = sub.add_parser("due")
    review.add_argument("codes", nargs="*")
    sub.add_parser("core")
    check = sub.add_parser("control")
    check.add_argument("--expect", choices=("ACTIVE", "PAUSED"), default="ACTIVE")
    args = p.parse_args(argv)
    if args.mode == "core":
        return core_status(detail=True)
    if args.mode == "control":
        return control(args.expect)
    if args.mode == "due":
        if set(args.codes) - set(CODES):
            p.error("无效方向")
        return due(args.codes or CODES)
    if args.chars <= 0:
        p.error("--chars 必须为正")
    if args.mode == "lane":
        active_lane_hint(args.code)
        paths = [p for v in dict.fromkeys(args.versions or [None]) for p in lane_files(args.code, v)]
        return pack(paths, args.chars)
    if args.offset < 0 or (args.offset and len(args.paths) != 1):
        p.error("偏移仅用于单个文件且不得为负")
    return pack(args.paths, args.chars, args.offset, args.section)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, ImportError, KeyError) as exc:
        print("待核", exc)
        sys.exit(3)
