"""One-shot view of local evidence and process ownership. No polling, dispatch or queue."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import psutil
import continuity
from controller_paths import find_repo_root, runtime_root
import plan_gate
from usage import context_hint

M = runtime_root(Path(__file__).resolve().parent)
D = M.parent
REPORTS = find_repo_root(Path(__file__).resolve().parent) / "docs/handoff/a2r_solvers/records"
_bindings_file = M / "bindings.json"
B = json.loads(_bindings_file.read_text(encoding="utf-8")) if _bindings_file.is_file() else {"lanes": {}}
LANES = B["lanes"]
EVENTS = M / "receipts.jsonl"

# PRE supplement only per renewal_20261219/A2R-PRE-SUPP-20261222-1145/status.md.
# Preserve existing receipts and evidence checks, including during closeout.
AUTO_HOLD = {"DIS": "只核收原末版 v1278，用户指定收束", "BUD": "用户暂停，v460 已归档", "DAM": "最后一项已完成，v928 归档暂停"}

PRE_REQUEST = "A2R-PRE-SUPP-20261222-1145"


PRE_FROZEN = {
    "01a29965-66bd-70e2-a31f-371a9f47da43",
    "01a29a64-9aaa-7762-8862-b774661d82c1",
    "01a29a78-e534-7f82-9a9f-8a028a5891a9",
}


def pre_hold(owner, root):
    if owner.get("request") != PRE_REQUEST or not owner.get("id") or owner["id"] in PRE_FROZEN:
        return "v892 及以前冻结，未核到现役补实验绑定"
    try:
        for p in root.iterdir():
            m = re.fullmatch(r"v(\d+)(?:[_-].+)?", p.name)
            if m and int(m[1]) >= 893 and p.is_dir():
                progress = p / "progress.md"
                if progress.is_file() and re.search(
                        r"(?:^|[\s|｜])接续｜收束｜" + re.escape(PRE_REQUEST) + r"(?=$|[\s|｜。])",
                        progress.read_text(encoding="utf-8-sig")):
                    return p.name + " 补实验已收束"
    except (OSError, ValueError):
        return "补实验进度待核"
    return ""


if "PRE" in LANES and (reason := pre_hold(LANES["PRE"], D / "A2R-PRE")):
    AUTO_HOLD["PRE"] = reason


def pre_delivery(folder, hold):
    """Read only. Keep the writing receipt visible even after PRE stops."""
    try:
        data = json.loads((folder / "delivery.json").read_text(encoding="utf-8-sig"))
        if (not isinstance(data, dict) or data.get("request") != PRE_REQUEST
                or data.get("target") != "f94d5ce2-5861-45f6-a258-d55852138d96"):
            return "交稿键或目标冲突，查原单，禁止发送"
        if data.get("verified") and data.get("reply") and data.get("accepted"):
            return "交稿已核，禁重发"
        if (folder / "delivery-intent.json").exists() or any(
                data.get(k) for k in ("intent", "sent", "accepted", "reply", "verified")):
            return "已有交稿记录，只核原会话实收、新回报和文件，禁重发"
        if hold.endswith("补实验已收束"):
            return "实验已停，立即按 status.md 核新单实测、清单和目标消息后处理一次交稿"
        return "待核本单实测收束，禁预发"
    except (OSError, ValueError):
        return "交稿记录不可核，查原件，禁止发送"


def receipts():
    if EVENTS.exists():
        for line in EVENTS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)

def classify(cwd, args):
    matches = set()
    items = ([cwd] if cwd else []) + list(args[1:])
    for arg in items:
        if not arg:
            continue
        if D.name.lower() in arg.lower():
            normalized = arg.replace(chr(92), "/").lower()
            for code in LANES:
                if f"{D.name}/a2r-{code.lower()}/" in normalized + "/":
                    matches.add(code)
        if not (arg.lower().endswith((".py", ".pyw")) or arg == cwd):
            continue
        if not cwd and not os.path.isabs(arg):
            continue
        try:
            rel = Path(os.path.abspath(os.path.join(cwd or "",arg))).relative_to(D)
        except (ValueError, OSError):
            continue
        if rel.parts and rel.parts[0].upper().startswith("A2R-"):
            code = rel.parts[0][4:].upper()
            if code in LANES:
                matches.add(code)
    return matches

def running():
    by_lane = {k:set() for k in LANES}
    uncertain = []
    for proc in psutil.process_iter(["pid","name"]):
        if proc.pid == os.getpid() or not (proc.info["name"] or "").lower().startswith(("python","py.exe","pythonw")):
            continue
        # A missing command line must not erase a usable working directory, or vice versa.
        try:
            try:
                cwd = proc.cwd()
            except (psutil.AccessDenied, OSError):
                cwd = None
            try:
                args = proc.cmdline()
            except (psutil.AccessDenied, OSError):
                args = []
            hits = classify(cwd, args)
            info = " ".join([cwd or "",*args[1:]]).lower()
            if not hits and (not cwd or not args or D.name.lower() in info):
                try:
                    env = proc.environ()
                    lane = env.get("A2R_LANE")
                    if lane in LANES and Path(env.get("A2R_DATA","")) == D:
                        hits.add(lane)
                except (psutil.AccessDenied, OSError):
                    pass
        except psutil.NoSuchProcess:
            continue
        if hits:
            for code in hits:
                by_lane[code].add(proc.pid)
            continue
        # A control/summary helper is not an experiment. An absolute external script
        # can be identified even if its working directory isn't available.
        if any(Path(arg).name in ("pulse.py","usage.py","resources.py","plan_gate.py") for arg in args[1:]) and M.name in info:
            continue
        external = any(os.path.isabs(arg) and arg.lower().endswith((".py",".pyw"))
                       and D.name.lower() not in arg.lower() for arg in args[1:])
        if D.name.lower() in info or not args or (not cwd and not external):
            uncertain.append(proc.pid)
    return by_lane, uncertain

def fingerprint(files):
    key = hashlib.sha256()
    for file in files:
        key.update(file.name.encode())
        key.update(file.read_bytes())
    return key.hexdigest()[:16]

def outstanding(code):
    """List report versions awaiting a review artifact, even when the lane has moved on."""
    floor=int(LANES[code]["from"][1:])
    missing=[]
    for report in REPORTS.glob(f"{code}-v*.md"):
        match=re.fullmatch(rf"{code}-v(\d+)(?:[_-].+)?", report.stem)
        if not match or int(match[1])<floor or report.stem.endswith("-review"):
            continue
        check=report.with_stem(report.stem+"-review")
        if not check.exists() or check.stat().st_mtime_ns < report.stat().st_mtime_ns:
            missing.append((int(match[1]),report.stem[len(code)+1:]))
    return ",".join(v for _,v in sorted(missing)) or "-"

def snapshot(code, *, show_marker=False):
    root = D / ("A2R-"+code)
    versions = [(int(m[1]),p.stat().st_mtime_ns,p) for p in root.iterdir()
                if p.is_dir() and (m:=re.fullmatch(r"v(\d+)(?:[_-].+)?",p.name))]
    n = max(v[0] for v in versions)
    dirs = sorted(p for i,_,p in versions if i==n)
    report = REPORTS / f"{code}-v{n}.md"
    evidence = sorted(x for x in REPORTS.glob(f"{code}-v{n}*.md")
                      if re.fullmatch(fr"{code}-v{n}(?:[_-].+)?\.md",x.name)
                      and not x.stem.endswith("-review"))
    briefs = [p/"brief.md" for p in dirs if (p/"brief.md").is_file()]
    progress = [p/"progress.md" for p in dirs if (p/"progress.md").is_file()]
    newest = max(progress,key=lambda p:p.stat().st_mtime_ns,default=None)
    updated = datetime.datetime.fromtimestamp(newest.stat().st_mtime).strftime("%m%d-%H:%M") if newest else "?"
    complete = report.is_file() and len(briefs)==len(dirs)
    key = code+"-v"+str(n)+"-"+fingerprint(evidence+briefs if complete else evidence+briefs+progress)
    hint = " 接续="+(AUTO_HOLD[code] if code in AUTO_HOLD else continuity.marker(newest)) if show_marker else ""
    return key, f"{','.join(p.name for p in dirs)} progress={updated} brief={len(briefs)}/{len(dirs)} report={int(report.exists())} review={int((REPORTS/f'{code}-v{n}-review.md').exists())}"+hint

def record(action,code,key,note=""):
    owner = LANES[code]
    if B["state"]!="active" or owner["state"]!="active" or not owner["id"]:
        raise SystemExit("not bound")
    if not re.fullmatch(code+r"-v\d+-[a-f0-9]{16}(?:-resume-[\w-]+)?", key):
        raise SystemExit("use the lane evidence key")
    history = [r for r in receipts() if r["code"]==code]
    prior = {r["key"]:r["action"] for r in history}
    prev = prior.get(key)
    plan = {}
    if action=="prepare":
        if code in AUTO_HOLD:
            raise SystemExit(f"{code} {AUTO_HOLD[code]}，禁止自动接续")
        continuity.history(B)
        if "-resume-" in key and not note.strip():
            raise SystemExit("resume requires new recovery evidence")
        live, unknown = running()
        if live[code] or unknown:
            raise SystemExit(f"check occupancy {live[code]} uncertain={unknown}")
        current = snapshot(code)[0]
        if key.split("-resume-")[0] != current:
            raise SystemExit("evidence changed")
        if prev not in (None,"unsent") or set(prior.values()) & {"prepare","sent"}:
            raise SystemExit("existing event or unresolved delivery")
        decision = plan_gate.check(sys.modules[__name__], code, live_key=current, rows=history)
        if not decision["ok"]:
            raise SystemExit(f"{code} 母窗清单未通过：{decision['reason']}")
        plan = {name: decision[name] for name in ("plan_id", "plan_sha256", "plan_stable_sha256", "science", "strategy")}
    elif not note or prev not in {"sent":{"prepare"}, "accepted":{"prepare","sent"}, "unsent":{"prepare","sent"}}.get(action,set()):
        raise SystemExit("check prior action and supply evidence")
    item = dict(time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), code=code,
                key=key, action=action, owner=owner["id"], evidence=note[:280], **plan)
    with EVENTS.open("a",encoding="utf-8") as out:
        out.write(json.dumps(item,ensure_ascii=False)+"\n")
        out.flush()
        os.fsync(out.fileno())
    print(action, key, owner["id"])

if __name__=="__main__":
    if len(sys.argv)>1:
        record(*sys.argv[1:])
    else:
        live,unknown = running()
        history = list(receipts())
        beats,owners = continuity.history(B)
        now = datetime.datetime.now().astimezone()
        print(continuity.summary(beats,owners,now), "| 先排空闲可续。收尾再取 continuity.py --snapshot 和五窗原生末轮，"
              "按 continuity.md 记录 active@回合ID 或独立查阻，执行本拍验收。bound 仅绑定。")
        closed = [b for b in beats if b["closed"]]
        print(B["state"],"controller",B["controller"],"ctx",context_hint(B["controller"]),"uncertain-PIDs",unknown,
              "| stage_review.md 核实决策。OBS 随原增量查过窄、扩张和收口。按版批核，按需 focus.py due；更正、漏核、原件照查。"
              "仅真实心跳按历史筛选。设备等待查 mobility/README.md。")
        print("新派发由现任 HUB 按 mother_plan.md 签 v2 清单并核上批验收。"
              "plan_gate.py strategy CODE 查调研题面和红灯，hold CODE 落持续冻结。"
              "check 只核准入，实收后用 plan_gate.py start CODE --item 项号 --event 原键一次性登记开工。")
        for lane,owner in LANES.items():
            try:
                key,summary = snapshot(lane,show_marker=True)
                past = [x for x in history if x["code"]==lane]
                last = past[-1] if past else {}
                action = last.get("action","-")
                prior = next((x["action"] for x in reversed(past) if x["key"]==key),"-")
                check = plan_gate.check(sys.modules[__name__], lane, live_key=key, rows=past)
                print(lane,"bound="+owner["state"],owner["id"],"pid",sorted(live[lane]),summary,
                      continuity.signals(closed,lane,key.split("-")[1]),
                      "ctx="+context_hint(owner["id"]),"review_due="+outstanding(lane),key,
                      "event="+prior, "last="+action, last.get("key","") if action in ("prepare","sent") else "",
                      "plan="+check.get("plan_id", "-"))
            except (OSError, ValueError) as error:
                print(lane,"UNKNOWN",str(error)[:180])
        print("PRE", PRE_REQUEST, pre_delivery(M / "renewal_20261219" / PRE_REQUEST, AUTO_HOLD.get("PRE", "")))
        from core_checkpoint import show
        show(LANES.keys() - AUTO_HOLD.keys())
