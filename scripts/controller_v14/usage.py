"""Local aggregate usage for bound windows and explicitly linked helpers. No message bodies."""
from collections import Counter
from datetime import datetime, date, time
from pathlib import Path
import argparse
import json
import os
import re

def source(home, key):
    # Native desktop sessions currently use time-ordered UUIDs.
    created = datetime.fromtimestamp(int(key.replace("-", "")[:12],16)/1000)
    for directory in (home/"sessions"/created.strftime("%Y/%m/%d"),home/"archived_sessions"):
        yield from directory.glob("rollout-*-"+key+".jsonl")

def path_for(home,key):
    if not key or not re.fullmatch(r"[0-9a-fA-F-]{36}", key):
        return None
    paths=list(source(home,key))
    if not paths:
        paths=list((home/"sessions").glob("*/*/*/rollout-*-"+key+".jsonl"))
    return paths[0] if len(paths)==1 else None

def context_hint(key):
    """Use the most recent actual request, including after context compaction."""
    try:
        path=path_for(Path(os.environ.get("CODEX_HOME") or Path.home()/".codex"),key)
        if not path:
            return "?"
        with path.open("rb") as f:
            f.seek(max(0,f.seek(0,2)-262144))
            for line in reversed(f.read().splitlines()):
                if b'"token_count"' not in line:
                    continue
                try:
                    info=json.loads(line)["payload"].get("info") or {}
                    last=info["last_token_usage"]
                    used=last.get("total_tokens") or last["input_tokens"]+last["output_tokens"]
                    pct=100*used/info["model_context_window"]
                    return f"{pct:.0f}%" + ("!" if pct>=60 else "")
                except (ValueError,KeyError,ZeroDivisionError,TypeError):
                    continue
    except (OSError,ValueError,OverflowError):
        pass
    return "?"

def summary(path, start, stop, children=None, parent=None):
    base = previous = None
    total = Counter()
    with path.open(encoding="utf-8") as f:
        for number,line in enumerate(f):
            if number==0 and parent:
                if json.loads(line)["payload"].get("parent_thread_id")!=parent:
                    raise ValueError("unverified parent")
            if children is not None and '"SubAgentActivity"' in line:
                try:
                    i=json.loads(line)["payload"]["item"]
                    if i.get("type")=="SubAgentActivity" and i.get("kind")=="started":
                        children.add(i["agent_thread_id"])
                except (KeyError,json.JSONDecodeError):
                    pass
                continue
            if '"token_count"' not in line and '"compacted"' not in line:
                continue
            try:
                event=json.loads(line)
                timestamp=datetime.fromisoformat(event["timestamp"]).timestamp()
                if timestamp>=stop:break
                p=event["payload"]
                if event["type"]=="compacted" and timestamp>=start: total["compact"]+=1
                if p.get("type")!="token_count" or not p.get("info"):continue
                new=p["info"]["total_token_usage"]
                if new==previous: continue
                current=Counter(input=new["input_tokens"],cached=new["cached_input_tokens"],out=new["output_tokens"])
                if timestamp>=start:
                    if base is not None and any(current[k]<base[k] for k in current):
                        raise ValueError("counter reset; inspect usage metadata")
                    total.update(current-(base or Counter()))
                    total["samples"]+=1
                    total["max_input"]=max(total["max_input"], p["info"]["last_token_usage"]["input_tokens"])
                base=current
                previous=new
            except (KeyError, json.JSONDecodeError):
                continue
    total["fresh"]=total["input"]-total["cached"]
    return total

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--day",type=date.fromisoformat,default=date.today())
    parser.add_argument("--previous",action="store_true")
    parser.add_argument("--since",type=time.fromisoformat,default=time.min)
    parser.add_argument("--roots-only",action="store_true")
    args=parser.parse_args()
    start=datetime.combine(args.day,args.since).timestamp()
    stop=datetime.combine(args.day,time.max).timestamp()
    home=Path(os.environ.get("CODEX_HOME") or Path.home()/".codex")
    from controller_paths import runtime_root
    b=json.loads((runtime_root(Path(__file__).resolve().parent)/"bindings.json").read_text(encoding="utf-8"))
    windows=b["previous"] if args.previous else {**{k:v["id"] for k,v in b["lanes"].items()},"HUB":b["controller"]}
    print(args.day, args.since, "previous" if args.previous else "auto", "local usage; not billing")
    print("lane fresh cached output peak_input compact samples")
    summed=Counter()
    helpers=Counter()
    seen=set(windows.values())
    partial=False
    for code,key in windows.items():
        if not key:print(code,"unbound");continue
        path=path_for(home,key)
        if not path: print(code,"unavailable");partial=True;continue
        children=set()
        counts=summary(path,start,stop,children)
        if not counts["samples"]:print(code,"no usage events")
        else:print(code,*(counts[k] for k in ("fresh","cached","out","max_input","compact","samples")))
        summed.update(counts)
        if args.roots_only:continue
        lane=Counter()
        for child in sorted(children-seen):
            try:
                child_path=path_for(home,child)
                if not child_path:raise ValueError("unavailable")
                sub=summary(child_path,start,stop,parent=key)
                seen.add(child)
                if sub["samples"]:
                    lane.update(sub)
                    lane["count"]+=1
            except (ValueError,KeyError,OSError):
                partial=True
                print(code,"child usage unavailable")
        if lane["count"]:
            print(f"  helpers({lane['count']})",lane["fresh"],lane["cached"],lane["out"])
            helpers.update(lane)
    for label,data in (("roots",summed),("helpers",helpers),("measured",summed+helpers)):
        if label=="helpers" and args.roots_only:continue
        print(label,data["fresh"],data["cached"],data["out"])
    if partial:print("partial coverage")
