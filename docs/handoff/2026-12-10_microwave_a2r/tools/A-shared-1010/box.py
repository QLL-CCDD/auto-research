import math, csv, itertools, numpy as np
from c2 import dist
rows = [r for r in csv.reader(open("reach3.csv"))]
xs = sorted({float(r[0]) for r in rows}); ys = sorted({float(r[1]) for r in rows}); ds = sorted({int(r[2]) for r in rows})
IK = np.zeros((len(xs), len(ys), len(ds)), bool); C2 = np.zeros_like(IK)
degs = np.arange(0, 100.5, 2.0)
for x, y, d, f in rows:
    i, j, k = xs.index(float(x)), ys.index(float(y)), ds.index(int(d))
    IK[i, j, k] = (f == "")
    yaw = math.radians(-90 + int(d))
    C2[i, j, k] = min(dist(float(x), float(y), yaw, "L", degs), dist(float(x), float(y), yaw, "R", degs)) >= 0.151
def boxes(ok):
    S = np.zeros((len(xs)+1, len(ys)+1, len(ds)+1), int); S[1:,1:,1:] = (~ok).cumsum(0).cumsum(1).cumsum(2)
    def bad(a,b,c,d_,e,f):
        return (S[b+1,d_+1,f+1]-S[a,d_+1,f+1]-S[b+1,c,f+1]-S[b+1,d_+1,e]+S[a,c,f+1]+S[a,d_+1,e]+S[b+1,c,e]-S[a,c,e])
    for a,b in itertools.combinations(range(len(xs)),2):
        for c,d_ in itertools.combinations(range(len(ys)),2):
            for e,f in itertools.combinations(range(len(ds)),2):
                if bad(a,b,c,d_,e,f)==0:
                    yield (xs[a],xs[b]),(ys[c],ys[d_]),(ds[e],ds[f])
all_ok = list(boxes(IK & C2))
vol = lambda B: (B[0][1]-B[0][0])*(B[1][1]-B[1][0])*(B[2][1]-B[2][0])
print("n boxes", len(all_ok))
for B in sorted(all_ok, key=vol, reverse=True)[:6]:
    print("MAX", B, "vol", round(vol(B),4))
# widest in xy with x range >= 0.10
for B in sorted([b for b in all_ok if b[2][1]-b[2][0]>=18], key=lambda b:((b[0][1]-b[0][0])*(b[1][1]-b[1][0]), vol(b)), reverse=True)[:3]:
    print("AREA", B)
# smallest change from the current box (same extents: 0.10 x 0.06 x 24 deg)
cur = np.array([0.57,0.67,-0.17,-0.11,-12,12], float); scale = np.array([0.02,0.02,0.02,0.02,6,6])
near = [b for b in all_ok if b[0][1]-b[0][0] >= 0.099 and b[1][1]-b[1][0] >= 0.059 and b[2][1]-b[2][0] >= 18]
for B in sorted(near, key=lambda b: (np.abs((np.array([*b[0],*b[1],*b[2]])-cur)/scale).sum(), -vol(b)))[:6]:
    print("NEAR", B)

import sys
sys.path.insert(0, "/home/Jiahuiyu/.stillfail/sessions/chat/c-43c35e50bc/workspace/a2r")
from a2r.benchmark.bimanual_rl.factory.workspace_viz import _reference_points
P = _reference_points(); N = len(P)
def frac(b):
    return ((P[:,0]>=b[0][0])&(P[:,0]<=b[0][1])&(P[:,1]>=b[1][0])&(P[:,1]<=b[1][1])).sum()/N
cache = {}
def fr(b):
    k = (b[0], b[1])
    if k not in cache: cache[k] = frac(b)
    return cache[k]
cand = [b for b in all_ok if b[2][1]-b[2][0] >= 18 and b[0][1]-b[0][0] >= 0.099]
for B in sorted(cand, key=lambda b: (fr(b), vol(b)), reverse=True)[:5]:
    print("REF", B, "tool_frac", round(fr(B), 4), "xy", round((B[0][1]-B[0][0])*(B[1][1]-B[1][0]),4))
