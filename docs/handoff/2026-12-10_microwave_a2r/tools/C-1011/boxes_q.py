import json, itertools, math, sys
import numpy as np
exec(open('scan_oven.py').read().split('def insert')[0].replace('from feas import mp, planner_at, scene, BASE', '').replace('sys.path.insert(0, sys.argv[3])', ''))
res = json.load(open('oven_scan.json'))
ok = {(r[0], r[1], r[2]) for r in res if r[5] == 'ok' and r[4] >= 0.1}
pts = {(r[0], r[1], r[2]) for r in res}
def stat(x0, x1, y0, y1, w0, w1):
    inb = [p for p in pts if x0 - 1e-6 <= p[0] <= x1 + 1e-6 and y0 - 1e-6 <= p[1] <= y1 + 1e-6 and w0 <= p[2] <= w1]
    frac = sum(p in ok for p in inb) / len(inb)
    clr = min(clearance(x, y, w) for x in np.linspace(x0, x1, 15) for y in np.linspace(y0, y1, 15) for w in np.linspace(w0, w1, 15))
    return round(frac, 3), round(clr, 3)
out = []
xs = [0.58, 0.60, 0.62, 0.66]; xe = [0.74, 0.76]; ys = [-0.38, -0.34, -0.30]; ye = [-0.14, -0.10, -0.06, -0.02]
for x0, x1, y0, y1, w0, w1 in itertools.product(xs, xe, ys, ye, (-36, -27, -18), (9, 18, 27, 36)):
    f, c = stat(x0, x1, y0, y1, w0, w1)
    if c >= 0.15 and w1 - w0 >= 45 and f >= 0.7 and x0 <= 0.64 and x1 >= 0.74:
        out.append((round((x1 - x0) * (y1 - y0) * (w1 - w0), 2), f, c, x0, x1, y0, y1, w0, w1))
out.sort(reverse=True)
for o in out[:8]: print(o)
print('---frac>=0.8'); 
for o in [o for o in out if o[1] >= 0.8][:6]: print(o)
