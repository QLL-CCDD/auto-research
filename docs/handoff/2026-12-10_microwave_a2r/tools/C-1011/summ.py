"""Summarise a harness result.json plus env logs: outcomes, stage steps, placement error, per-failure last lines."""
import json, sys, os, collections, re
d = json.load(open(sys.argv[1] + "/result.json"))
s = d["summary"]
print({k: s[k] for k in ("n_valid", "n_success", "success_rate", "steps_p50", "steps_p95", "failed_at", "inter_arm_vetoes")}, d.get("home"))
print("outcomes", collections.Counter(e["outcome"] for e in d["envs"]), "terms", collections.Counter(e.get("failure_term") for e in d["envs"]))
st = collections.defaultdict(list)
for e in d["envs"]:
    for k, v in e["stage_steps"].items(): st[k].append(v)
print("stage median steps", {k: sorted(v)[len(v) // 2] for k, v in st.items()})
err = collections.Counter()
for e in d["envs"]:
    if e["outcome"] == "success": continue
    L = open(f"{sys.argv[1]}/logs/env_{e['env']:04d}.log").read().strip().splitlines()
    err[(e["outcome"], e["stage"], (e.get("error") or "")[:90])] += 1
for k, v in err.most_common(): print(v, k)
for e in [e for e in d["envs"] if e["outcome"] in ("timeout", "script_done_no_success", "failure")][:3]:
    print("--- env", e["env"], e["outcome"])
    print("\n".join(open(f"{sys.argv[1]}/logs/env_{e['env']:04d}.log").read().strip().splitlines()[-12:])[:1500])
