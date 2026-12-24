"""A2R local retention at existing version and review checkpoints. No timer."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import stat

from controller_paths import find_repo_root, runtime_root

M = runtime_root(Path(__file__).resolve().parent)
D = M.parent
RECORDS = find_repo_root(Path(__file__).resolve().parent) / "docs/handoff/a2r_solvers/records"
VAULT = Path("E:/AutoResearchEvidence_33539") / D.name / "mainline"
LANES = ("DIS", "PRE", "CPL", "DAM", "BUD")
FIRST = dict(DIS=1117, PRE=773, CPL=415, DAM=929, BUD=461)
MB = 1024**2
GB = 1024**3
C_RESERVE, E_RESERVE = 20, 25
KINDS = ("主线", "反例", "简记", "待核")
TEMP_TYPES = {".npz", ".npy", ".tmp", ".log", ".o", ".pt", ".bin", ".csv", ".jsonl"}
MARK = re.compile(r"^留存｜(主线|反例|简记|待核)｜([^｜\n]+)｜(可清临时|保留临时)$", re.M)


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def plain(p):
    st = p.lstat()
    need(not (getattr(st, "st_file_attributes", 0) & 0x400)
         and not p.is_symlink() and p.resolve(strict=True) == p, p)
    return st


def version(lane, v):
    need(lane in LANES and type(v) is int and v >= FIRST[lane], "不处理历史或非法版本")
    directory = D / ("A2R-" + lane) / f"v{v}"
    plain(directory)
    need(directory.is_dir(), directory)
    return directory


def versions(lane):
    root = D / ("A2R-" + lane)
    return sorted(int(p.name[1:]) for p in root.iterdir()
                  if re.fullmatch(r"v[1-9]\d*", p.name) and p.is_dir())


def label(d):
    brief = d / "brief.md"
    if not brief.is_file():
        return None
    text = brief.read_text(encoding="utf-8-sig").rstrip()
    tags = MARK.findall(text)
    return tags[0] if len(tags) == 1 and MARK.fullmatch(text.splitlines()[-1]) else None


def room():
    c = shutil.disk_usage(D).free / GB
    try:
        e = shutil.disk_usage(VAULT.parent).free / GB
    except OSError:
        e = None
    return c, e


def hint(lane):
    c, e = room()
    e_text = f"{e:.1f}" if e is not None else "不可用"
    alert = " 余量低，先精简，避免大副本。" if c < C_RESERVE or e is None or e < E_RESERVE else ""
    print(f"{lane} 留存 C {c:.1f} / E {e_text} GiB 可用。{alert}"
          "普通失败只留结论和必要小表，批量中间量写 _transient。"
          "主线/反例另存，brief 末行按 controller_v14/retention.md 标记。停止令优先。")
    if lane in LANES:
        for v in versions(lane)[-5:]:
            if v < FIRST[lane]:
                continue
            d = version(lane, v)
            if not (d / "brief.md").is_file() or label(d):
                continue
            c_bytes, e_bytes, _ = size(d)
            if c_bytes + e_bytes > 32 * MB:
                print(f"{lane} v{v} 已有简报但未分类，约 {(c_bytes+e_bytes)/MB:.1f} MiB。"
                      "先核复用和复核状态，保留必要证据。下一版避免重复保存整批状态。")


def size(p):
    """Account by actual target. Follow only the single designated E directory."""
    c = e = recent = 0
    cutoff = datetime.datetime.now().timestamp() - 86400
    for base, dirs, files in os.walk(p, followlinks=False, onerror=raise_error):
        for name in dirs[:]:
            q = Path(base) / name
            if q.is_symlink() or q.is_junction():
                dirs.remove(name)
                if q == p / "_evidence" and q.resolve(strict=True) == VAULT / p.parent.name / p.name:
                    a, b, added = size(q.resolve(strict=True))
                    e += a + b
                    recent += added
                else:
                    raise ValueError(f"另有联接，需单核 {q}")
        for name in files:
            f = Path(base) / name
            need(not f.is_symlink(), f)
            s = f.stat()
            c += s.st_size
            if getattr(s, "st_birthtime", s.st_ctime) >= cutoff:
                recent += s.st_size
    return c, e, recent


def raise_error(error):
    raise error


def fingerprint(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def eligible(lane, v, d):
    need(version(lane, v) == d, d)
    tag = label(d)
    need(tag and tag[0] != "待核" and tag[2] == "可清临时" and tag[1].strip(), "未授权清临时")
    report = RECORDS / f"{lane}-v{v}.md"
    review = RECORDS / f"{lane}-v{v}-review.md"
    brief = d / "brief.md"
    for p in (brief, d / "progress.md", report, review):
        need(plain(p).st_size > 0 and p.is_file(), p)
    need(review.stat().st_mtime_ns >= max(report.stat().st_mtime_ns, brief.stat().st_mtime_ns),
         "复核早于结论")
    for base, dirs, names in os.walk(d, followlinks=False, onerror=raise_error):
        for name in dirs + names:
            need(not name.lower().endswith((".pending", ".incomplete"))
                 and name.upper() not in ("KEEP_LOCAL", "KEEP_TEMP"), "存在保护或在途标记")
        for name in dirs[:]:
            child = Path(base) / name
            if child.is_symlink() or child.is_junction():
                need(child == d / "_evidence" and child.is_junction()
                     and child.resolve(strict=True) == VAULT / d.parent.name / d.name,
                     "存在未核验的目录联接")
                dirs.remove(name)
    return review


def cleanup(lane, v, apply=False):
    d = version(lane, v)
    review = eligible(lane, v, d)
    temp = d / "_transient"
    plain(temp)
    need(temp.is_dir(), temp)
    files = []
    dirs = []
    for base, children, names in os.walk(temp, followlinks=False, onerror=raise_error):
        for name in children:
            child = Path(base) / name
            plain(child)
            dirs.append(child)
        for name in names:
            f = Path(base) / name
            s = plain(f)
            need(stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and f.suffix.lower() in TEMP_TYPES
                 and s.st_mtime_ns <= review.stat().st_mtime_ns, f)
            files.append((f, s.st_size, s.st_mtime_ns))
    amount = sum(n for _, n, _ in files)
    if apply:
        # Only the lane-approved scratch area. Re-check metadata before removal.
        eligible(lane, v, d)
        with (M / "retention_log.jsonl").open("a", encoding="utf-8") as log:
            def record(event):
                row = dict(event=event, lane=lane, v=v, files=len(files), bytes=amount,
                           time=datetime.datetime.now().astimezone().isoformat(),
                           review=fingerprint(review), brief=fingerprint(d / "brief.md"))
                log.write(json.dumps(row) + "\n")
                log.flush()
                os.fsync(log.fileno())
            record("plan")
            for f, n, t in files:
                s = plain(f)
                need(f.is_relative_to(temp) and s.st_nlink == 1 and
                     (s.st_size, s.st_mtime_ns) == (n, t), f)
                f.unlink()
            for child in reversed(dirs):
                plain(child)
                child.rmdir()
            plain(temp)
            temp.rmdir()
            record("done")
    return amount


def prepare(lane, v):
    """Create an empty data directory on E before writing selected mainline data."""
    import _winapi
    d = version(lane, v)
    dest = VAULT / d.parent.name / d.name
    link = d / "_evidence"
    plain(VAULT.parent)
    need(not os.path.lexists(link) and not os.path.lexists(dest), "目标已存在，禁止覆盖")
    need(shutil.disk_usage(VAULT.parent).free > E_RESERVE * GB, "E 盘余量不足")
    for p in (VAULT, dest.parent, dest):
        p.mkdir(exist_ok=p != dest)
        plain(p)
    _winapi.CreateJunction(str(dest), str(link))
    need(link.is_junction() and link.resolve(strict=True) == dest, link)
    print(link, "->", dest)


def report(lane, apply=False):
    vs = [v for v in versions(lane) if v >= FIRST[lane]]
    hot = cold = removed = unknown = recent = 0
    attention = []
    for v in vs:
        try:
            d = version(lane, v)
            tag = label(d)
            if (d / "_transient").exists() and tag and tag[2] == "可清临时":
                try:
                    n = cleanup(lane, v, apply)
                    if apply:
                        removed += n
                    elif n:
                        attention.append((n, v, "复核后可清"))
                except (OSError, ValueError) as err:
                    print(lane, v, "保留临时", str(err)[:120])
            a, b, added = size(d)
            recent += added
            hot += a
            cold += b
            if not tag or tag[0] == "待核":
                unknown += 1
            target = (1 if tag and tag[0] == "简记" else 32) * MB
            if a + b > target:
                attention.append((a + b, v, tag[0] if tag else "未分类"))
        except (OSError, ValueError) as err:
            print(lane, v, "需核", str(err)[:120])
    print(lane, f"自 v{FIRST[lane]} 共 {len(vs)} 版，C/E {hot/MB:.1f}/{cold/MB:.1f} MiB，"
          f"近一天新建仍存 {recent/MB:.1f} MiB，待核或未标 {unknown}，已清 {removed/MB:.1f} MiB，重点核查",
          [(v, round(n/MB, 1), t) for n, v, t in sorted(attention, reverse=True)[:5]])
    return recent


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("check", "sweep", "prepare"))
    ap.add_argument("lane", nargs="?", choices=LANES)
    ap.add_argument("version", type=int, nargs="?")
    args = ap.parse_args()
    if args.action == "prepare":
        need(args.lane and args.version, "需要方向与版本号")
        prepare(args.lane, args.version)
    else:
        need(args.version is None, "检查只按线")
        hint(args.lane or "五线")
        total = sum(report(lane, args.action == "sweep")
                    for lane in ([args.lane] if args.lane else LANES))
        if total >= GB:
            print("近一天新增仍存达 1 GiB，优先查大项及在途，复核后精简重复输出。")

