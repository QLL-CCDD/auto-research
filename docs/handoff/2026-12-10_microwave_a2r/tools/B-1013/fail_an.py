import collections, math, os, re, sys, glob
import numpy as np, torch
C = collections.Counter(); ex = {}
by = collections.defaultdict(lambda: [0, 0])
for d in sys.argv[1:]:
    s = torch.load(os.path.join(d, "start_snapshot.pt"), map_location="cpu", weights_only=False)
    root = s["rows"]["extra/art/oven/root"]
    for f in sorted(glob.glob(os.path.join(d, "logs", "env_*.log"))):
        i = int(re.findall(r"env_(\d+)", f)[0]); t = open(f).read()
        w, x, y, z = (float(v) for v in root[i, 3:7]); yaw = math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
        plans = re.findall(r"plan \(([^)]*)\) door ([0-9.]+)", t)
        for k, (c, deg) in enumerate(plans):
            key = (k, ",".join(v.strip() for v in c.split(",")))
            by[key][1] += 1; by[key][0] += "outcome: success" in t
        if "outcome: success" in t: continue
        st = re.findall(r"\]\[(\w+)\] outcome", t); err = re.search(r"RuntimeError: (.*)", t)
        e = err.group(1) if err else re.findall(r"outcome: (.*)", t)[-1]
        m = re.search(r"stuck at ([0-9.]+)", e)
        key = (st[-1] if st else "?", re.sub(r"[0-9.]+", "N", e)[:40], int(float(m.group(1))//15*15) if m else None)
        C[key] += 1; ex.setdefault(key, (f, round(float(root[i,0]),2), round(float(root[i,1]),2), round(yaw)))
for k, v in C.most_common(10): print(v, k, ex[k])
print("plan (order, contact) -> success/total")
for k, v in sorted(by.items()):
    if v[1] >= 8: print(k, f"{v[0]}/{v[1]}")
