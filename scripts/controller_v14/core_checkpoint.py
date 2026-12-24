"""Read local checkpoints and the designated review register once. Never send or decide."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

from controller_paths import runtime_root

ROOT = runtime_root(Path(__file__).resolve().parent).parent
# Include the version open when the user introduced the rule, even after rotation.
START = {"CPL": 544, "PRE": 889, "DIS": 1278, "DAM": 928, "BUD": 460}
MARK = re.compile(r"核心重审\s*[｜|]")


def reminder():
    print("核心设计或对象、机制/方法、强对照、价值来源、目标量、范围实变，立即在 progress.md 记"
          "「核心重审｜变化项｜旧→新｜对照与证据｜待双向复核」，同检查点报当前唯一 HUB。"
          "简单法追平须重选贡献或建议停调。见 core_checkpoint.md。")


def marks(root, lanes):
    found = {}
    errors = []
    for lane in sorted(lanes):
        base = root / ("A2R-" + lane)
        try:
            versions = sorted((int(m[1]), p) for p in base.iterdir()
                              if (m := re.fullmatch(r"v(\d+)(?:[_-].+)?", p.name))
                              and int(m[1]) >= START[lane] and p.is_dir())
        except (OSError, KeyError) as exc:
            errors.append(f"{lane} {exc}")
            continue
        if not versions:
            errors.append(f"{lane} 未见生效后版本")
        for _, folder in versions:
            path = folder / "progress.md"
            try:
                if not path.resolve().is_relative_to(base.resolve()):
                    raise ValueError("非本线文件")
                stat = path.stat()
                lines = path.read_text(encoding="utf-8-sig").splitlines()
                if path.stat().st_mtime_ns != stat.st_mtime_ns:
                    raise ValueError("读取时变化")
                for n, line in enumerate(lines, 1):
                    match = MARK.search(line)
                    if not match:
                        continue
                    ref = f"{lane}/{folder.name}/progress.md#{n}"
                    parts = [s.strip() for s in re.split("[｜|]", line[match.end():])]
                    if len(parts) < 4 or not all(parts) or "→" not in parts[1]:
                        errors.append(f"{ref} 标记不完整")
                    key = (lane, "｜".join(parts))
                    found.setdefault(key, []).append(ref)
            except (OSError, ValueError) as exc:
                errors.append(f"{lane}/{folder.name} {exc}")
    return found, errors


def register(root):
    directory = (root / "core_review").resolve()
    script = directory / "review.py"
    if not script.is_file():
        raise ValueError("未找到 core_review/review.py")
    result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(script), "status"],
                            cwd=directory, capture_output=True, encoding="utf-8", timeout=15)
    output = result.stdout.strip()
    if result.returncode or not output:
        raise ValueError(f"status 退出 {result.returncode}，{result.stderr.strip()} {output or '未读到登记'}")
    return output


def reconcile(root, found, output, lanes):
    """Link each signal to a case by its verified event, never by version proximity."""
    cases = {s.split()[0] for s in output.splitlines() if s.strip()}
    log = root / "controller_v14/renewal_20261219/events.jsonl"
    links = {}
    for line in log.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("event") == "core_review_link" and event["lane"] in lanes:
            links[event["marker_ref"]] = (event["marker_sha256"], event["case_id"])
    errors = []
    for (_, text), refs in found.items():
        digest = sha256(text.encode()).hexdigest()
        matches = set()
        for ref in refs:
            if ref in links:
                sha, case = links.pop(ref)
                if sha == digest:
                    matches.add(case)
                else:
                    errors.append(f"{ref} 标记内容变化")
        if len(matches) != 1:
            errors.append(f"{refs[0]} 核变更与原单，缺唯一匹配")
        elif not matches <= cases:
            errors.append(f"{refs[0]} {next(iter(matches))} 未见登记，核原办理人")
    errors.extend(f"{ref} 原标记位置变化" for ref in links)
    return errors


def show(lanes, detail=False, root=None):
    if root is None:
        root = ROOT
    found, errors = marks(root, lanes)
    print("核心重审｜逐项核原题、上次实审和本次证据，漏标也查。历史标记只定位，按 core_checkpoint.md 对账，勿重派。")
    items = list(found.items())
    for (_, text), refs in items if detail else items[-3:]:
        if detail:
            print(" ".join(refs), "marker_sha256=" + sha256(text.encode()).hexdigest(), text)
        else:
            print(refs[0], text.split("｜", 1)[0])
    if len(items) > 3 and not detail:
        print(f"共 {len(items)} 项，完整位置见 focus.py core")
    try:
        output = register(root)
        print("core_review/review.py status", output if detail else output[:1200])
        if not detail and len(output) > 1200:
            print("状态未显示完，须查 focus.py core")
        errors.extend(reconcile(root, found, output, lanes))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as exc:
        errors.append(str(exc))
    for error in errors:
        print("核心重审待核", error)
    return 3 if errors else 0
