"""Summarize a harness run: success by start door angle, failure messages, door angle opened by the approach."""
import collections, glob, json, os, re, sys

d = sys.argv[1]
r = json.load(open(os.path.join(d, "result.json")))["summary"]
print({k: r[k] for k in ("n_valid", "n_success", "success_rate", "steps_p50", "steps_p95", "failed_at", "inter_arm_vetoes")})
bins, why, slips = collections.defaultdict(lambda: [0, 0]), collections.Counter(), [0, 0]
for f in sorted(glob.glob(os.path.join(d, "logs", "env_*.log"))):
    s = open(f).read()
    m = re.search(r"plan .*? door ([0-9.]+)|at door (\d+) deg", s)
    deg = float(m.group(1) or m.group(2)) if m else -1
    ok = "outcome: success" in s
    b = int(deg // 10 * 10)
    bins[b][0] += ok
    bins[b][1] += 1
    if " slip " in s:
        slips[0] += ok
        slips[1] += 1
    if not ok:
        e = re.search(r"RuntimeError: (.*)", s)
        stage = re.findall(r"\]\[(\w+)\] outcome", s)
        why[(stage[-1] if stage else "?", re.sub(r"[0-9.]+ deg", "N deg", e.group(1)) if e else re.findall(r"outcome: (\w+)", s)[-1:] and re.findall(r"outcome: (\w+)", s)[-1])] += 1
        print(" fail", os.path.basename(f), "door", deg, stage[-1:] , e.group(1) if e else re.findall(r"outcome: (.*)", s)[-1:])
print("by start door bin:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(bins.items())})
print("slip recovery success:", f"{slips[0]}/{slips[1]}")
print("failures:", dict(why))
