"""Read-only coverage checks for existing HUB records. Never sends or schedules."""
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
from contextlib import closing
import sys

from controller_paths import runtime_root

ROOT = runtime_root(Path(__file__).resolve().parent)
R = ROOT / "renewal_20261219"
STATES = {"活动", "已接", "待核", "待收", "受阻", "停令"}
CODES = {"CPL", "DIS", "PRE", "DAM", "BUD"}


def collect(events, binding):
    """Use real arrivals only. A manual inspection cannot replace or age a beat."""
    beats = {}
    enabled = False
    for row in events:
        if (row.get("controller"), row.get("automation"), row.get("batch")) != (
                binding["controller"], binding["heartbeat"], binding["batch"]):
            continue
        event, tid = row.get("event"), row.get("turnId")
        if event == "continuity_enabled":
            enabled = True
        if not tid:
            continue
        if event == "heartbeat_arrived":
            beats.setdefault(tid, dict(tid=tid, actual=datetime.fromisoformat(row["actual"]),
                                       enabled=enabled, closed=False, lanes={}))
        elif tid in beats and event in ("heartbeat_review", "continuity_correction"):
            beat = beats[tid]
            if event == "heartbeat_review":
                beat["closed"] = True
            if isinstance(row.get("continuity"), dict):
                beat["lanes"] = row["continuity"]
                beat["reported_at"] = row.get("at")
    return sorted(beats.values(), key=lambda x: x["actual"])


def valid(entry):
    return (isinstance(entry, list) and len(entry) == 3
            and all(isinstance(v, str) and v.strip() for v in entry)
            and re.fullmatch(r"v\d+(?:[-_].+)?", entry[0]) is not None
            and entry[1] in STATES)


def issues(beat, owners, receipts):
    if not beat["enabled"]:
        return []
    errors = [] if beat["closed"] else ["缺收尾"]
    for code, owner in owners.items():
        entry = beat["lanes"].get(code)
        if not valid(entry):
            errors.append(code + "缺处置")
            continue
        _, state, note = entry
        last = {r["key"]: r for r in receipts if r.get("code") == code and r.get("owner") == owner}
        if state == "已接" and not any(r["action"] == "accepted" and k in note.split()
                                      and datetime.fromisoformat(r["time"]) >= beat["actual"].replace(microsecond=0)
                                      for k, r in last.items()):
            errors.append(code + "接单键不符")
        if state != "待核" and any(r["action"] in ("prepare", "sent") for r in last.values()):
            errors.append(code + "有未决回执")
    return errors


def signals(beats, code, version):
    streak = []
    for beat in reversed(beats):
        entry = beat["lanes"].get(code)
        if not beat["enabled"] or not valid(entry):
            break
        if streak and entry[:2] != streak[-1][:2]:
            break
        streak.append(entry)
    if not streak:
        return "-"
    previous, state, _ = streak[0]
    if version != previous:
        return "版本变化核实物" if state in ("已接", "受阻", "待核") else "核增量"
    if state == "已接":
        return "已接同版核实际执行"
    if state in ("待核", "待收"):
        return state + "先对账勿重发"
    if len(streak) >= 2 and state in ("受阻", "活动"):
        return f"{len(streak)}拍{state}同版核替代和实进度"
    return "上拍" + state


def history(binding):
    gen = json.loads((R / "generation.json").read_text("utf-8-sig"))
    if (gen["state"] != "active" or binding["state"] != "active"
            or set(gen["lanes"]) != CODES or len(set(gen["lanes"].values())) != len(CODES)
            or any(binding[k] != gen[k] for k in ("controller", "heartbeat"))
            or gen["lanes"] != {k:v["id"] for k,v in binding["lanes"].items()}):
        raise ValueError("总控、代次或分线冲突，停派核对")
    with (R / "events.jsonl").open(encoding="utf-8-sig") as stream:
        return collect((json.loads(s) for s in stream if s.strip()), gen), gen["lanes"]


def summary(beats, owners, now):
    if not beats:
        return "无可核的实到"
    last = beats[-1]
    minutes = int((now - last["actual"]).total_seconds() // 60)
    out = [f"最近登记实到{last['actual']:%H:%M} 距今{minutes}分"]
    if (now - last["actual"]).total_seconds() > 5400 or (len(beats) > 1 and (last["actual"] - beats[-2]["actual"]).total_seconds() > 5400):
        out.append("实到间隔异常，核宿主")
    # At pulse time the current arrival may already be logged but is still open.
    previous = beats[:-1] if not last["closed"] and minutes < 60 else beats
    for b in previous[-2:]:
        if not b["enabled"]:
            continue
        missing = [k for k in owners if not valid(b["lanes"].get(k))]
        if not b["closed"] or missing:
            out.append(f"{b['actual']:%H:%M}补核" + (",".join(missing) or "收尾"))
    return " ".join(out)


def marker(path):
    if not path:
        return "无"
    for line in reversed(path.read_text("utf-8-sig", errors="replace").splitlines()[-8:]):
        m = re.search(r"接续[｜|](继续|受阻|待收)[｜|]([^｜|]+)[｜|](.+)", line)
        if m:
            return m[1]
        # A single paragraph may label the three fields instead of using a final bar.
        # This only identifies the lane marker. The HUB evidence and lifecycle checks still apply.
        if re.search(r"(?:^|[｜|\s])接续[｜|]受阻[｜|][^｜|]+。实查替代[：:][^｜|]+。依据[ ：:][^｜|]+。恢复条件(?:为|[：:])[^｜|。\s]+", line):
            return "受阻"
    return "未标"


def lifecycle(path):
    """Use only lifecycle events in the current rollout. The history index can
    still point to a previous segment after a restart."""
    latest = ("unknown", "-")
    with path.open("rb") as stream:
        for raw in stream:
            if not raw.endswith(b"\n"):
                return "unknown", "-"
            if not any(t in raw[:150] for t in (b'"task_started"', b'"task_complete"', b'"turn_aborted"')):
                continue
            row = json.loads(raw)
            if row.get("type") != "event_msg":
                continue
            p = row["payload"]
            status = {"task_started": "open", "turn_aborted": "interrupted",
                      "task_complete": "failed" if p.get("error") else "completed"}.get(p["type"])
            if status:
                latest = status, p["turn_id"]
    return latest


def latest_progress(root):
    versions = [(int(m[1]), p) for p in root.iterdir()
                if (m := re.fullmatch(r"v(\d+)(?:[_-].+)?", p.name)) and p.is_dir()]
    n = max(i for i, _ in versions)
    files = [p / "progress.md" for i, p in versions if i == n]
    if not all(p.is_file() and p.stat().st_size for p in files):
        return f"v{n}", "缺进度"
    markers = {marker(p) for p in files}
    return f"v{n}", markers.pop() if len(markers) == 1 else "分支冲突"


def observe(owners):
    """One read per bound lane. Neither open nor an unchanged file means idle."""
    db = Path.home() / ".codex" / "state_5.sqlite"
    paths = {}
    try:
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=2)) as conn:
            for code, owner in owners.items():
                result = conn.execute("SELECT rollout_path FROM threads WHERE id=?", (owner,)).fetchone()
                if result and result[0] and owner in Path(result[0]).name:
                    paths[code] = Path(result[0])
    except sqlite3.Error:
        paths.clear()
    data = {}
    for code in owners:
        version, mark, status, turn = "?", "未知", "unknown", "-"
        try:
            version, mark = latest_progress(ROOT.parent / ("A2R-" + code))
            status, turn = lifecycle(paths[code])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        data[code] = (version, mark, status, turn)
    return data


def final_issues(beat, owners, observed, now):
    """Receipt validation is separate. Check again AFTER the HUB writes its review."""
    errors = []
    try:
        reported = datetime.fromisoformat(beat["reported_at"])
        fresh = reported >= beat["actual"] and 0 <= (now - reported).total_seconds() <= 180
    except (ValueError, TypeError, KeyError):
        fresh = False
    if not fresh:
        errors.append("收尾时间过期或缺失，重取原生状态并追加本拍更正")
    for code in owners:
        entry = beat["lanes"].get(code)
        if not valid(entry):
            errors.append(code + "缺处置")
            continue
        version, state, note = entry
        current, mark, status, turn = observed[code]
        if state in ("停令", "待核"):
            continue
        if version != current:
            errors.append(f"{code}版本已变 {version}→{current}，重核末版")
        if status == "unknown" or mark in ("缺进度", "分支冲突", "未知"):
            errors.append(f"{code}证据不全，转待核")
        if state in ("已接", "活动"):
            if status != "open" or "active@" + turn not in note.split():
                errors.append(f"{code}回合已结束或原生回合不符 {status}，核末轮与替代路径")
            proof = [t for t in note.split() if not t.startswith(("active@", code + "-v"))]
            if not proof:
                errors.append(code + "缺本轮实际进度依据")
            if mark == "受阻":
                errors.append(code + "末版受阻与活动冲突，核实后更新处置")
        elif state == "受阻":
            if status != "completed" or mark != "受阻":
                errors.append(code + "不可把故障、在途或局部收口当整线受阻")
            if not all(re.search(r"(?:^|\s)" + k + r"=\S+", note)
                       for k in ("替代", "依据", "恢复")):
                errors.append(code + "缺总控独立核查的替代、依据或恢复条件")
        elif state == "待收" and not re.search(r"(?:^|\s)原单=\S+", note):
            errors.append(code + "待收缺原单，先对账")
    return errors


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("请传本次真实心跳 turnId")
    b = json.loads((ROOT / "bindings.json").read_text("utf-8-sig"))
    beats, owners = history(b)
    if sys.argv[1] == "--snapshot":
        for code, row in observe(owners).items():
            print(code, *row)
        print("open 只说明未见终态，另核原生 active 与 turnId。结束后先查替代和在途，勿盲重派。")
        sys.exit(0)
    if not beats or beats[-1]["tid"] != sys.argv[1] or not beats[-1]["enabled"]:
        raise SystemExit("非启用后最近实到，不能当作本拍")
    with (ROOT / "receipts.jsonl").open(encoding="utf-8-sig") as stream:
        errors = issues(beats[-1], owners, [json.loads(s) for s in stream if s.strip()])
    observed = observe(owners)
    errors += final_issues(beats[-1], owners, observed, datetime.now().astimezone())
    if b != json.loads((ROOT / "bindings.json").read_text("utf-8-sig")) or history(b)[0][-1] != beats[-1]:
        errors.append("绑定或本拍记录已变，重新核对")
    if errors:
        raise SystemExit("待补核 " + " ".join(errors))
    for code, entry in beats[-1]["lanes"].items():
        if code in owners:
            print(code, entry[0], entry[1], signals(beats, code, entry[0]))
    pending = [k for k in owners if beats[-1]["lanes"][k][1] not in ("活动", "已接")]
    if pending:
        print("已有处置，未全部运行，须报告 " + ",".join(pending) + "。按处置对账，不自动补派。")
        sys.exit(2)
    print("五线末轮及进度已对照。已接只说明接单，开算和结果仍须实物。")
