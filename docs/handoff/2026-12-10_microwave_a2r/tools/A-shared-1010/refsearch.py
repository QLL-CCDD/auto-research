import csv, itertools, sys
import numpy as np
sys.path.insert(0, "/root/autodl-tmp/qll/issue1010/a2r")
from a2r.benchmark.bimanual_rl.factory.workspace_viz import _reference_points
P = _reference_points(); N = len(P)
exec(open("boxsearch.py").read().split("res = []")[0].replace("sys.argv[1]", "'scan_open2.csv'"))
cache = {}
def frac(x0, x1, y0, y1):
    k = (x0, x1, y0, y1)
    if k not in cache:
        cache[k] = ((P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)).sum() / N
    return cache[k]
res = []
for a, b in itertools.combinations(range(len(xs)), 2):
    for c, d in itertools.combinations(range(len(ys)), 2):
        for e, f in itertools.combinations(range(len(ds)), 2):
            if ds[f] - ds[e] < 29 or total(SH, a, b, c, d, e, f) > 0: continue
            fr = total(SO, a, b, c, d, e, f) / ((b-a+1)*(d-c+1)*(f-e+1))
            if fr < 0.92: continue
            box = (xs[a], xs[b], ys[c], ys[d], ds[e], ds[f])
            res.append((frac(*box[:4]), (xs[b]-xs[a])*(ys[d]-ys[c]), ds[f]-ds[e], fr, box))
for span in (30, 37, 45):
    sel = [r for r in res if r[2] >= span - 0.6]
    print("span>=", span, "best ref frac:")
    for r in sorted(sel, key=lambda r: (round(r[0], 4), r[1] * r[2]), reverse=True)[:3]:
        print("  tool %.4f area %.4f yaw %.1f ok %.3f box %s" % r)
for box in ((0.63, 0.84, -0.62, -0.26, -52.5, -15.0), (0.63, 0.84, -0.62, -0.14, -45.0, -15.0), (0.57, 0.84, -0.59, -0.26, -45.0, -15.0)):
    print("box", box, "tool_frac", round(frac(*box[:4]), 4))
