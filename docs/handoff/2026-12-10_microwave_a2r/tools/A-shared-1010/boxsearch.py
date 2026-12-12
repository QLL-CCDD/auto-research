import csv, itertools, sys, collections
import numpy as np
rows = list(csv.reader(open(sys.argv[1])))
xs = sorted({float(r[0]) for r in rows}); ys = sorted({float(r[1]) for r in rows}); ds = sorted({float(r[2]) for r in rows})
OK = np.zeros((len(xs), len(ys), len(ds))); HARD = np.ones_like(OK)
for r in rows:
    i, j, k = xs.index(float(r[0])), ys.index(float(r[1])), ds.index(float(r[2]))
    OK[i, j, k] = r[6] == ""; HARD[i, j, k] = r[6] in ("c2", "left_home")
def integral(a):
    S = np.zeros((a.shape[0] + 1, a.shape[1] + 1, a.shape[2] + 1)); S[1:, 1:, 1:] = a.cumsum(0).cumsum(1).cumsum(2); return S
SO, SH = integral(OK), integral(HARD)
def total(S, a, b, c, d, e, f):
    return (S[b+1,d+1,f+1]-S[a,d+1,f+1]-S[b+1,c,f+1]-S[b+1,d+1,e]+S[a,c,f+1]+S[a,d+1,e]+S[b+1,c,e]-S[a,c,e])
res = []
for a, b in itertools.combinations(range(len(xs)), 2):
    for c, d in itertools.combinations(range(len(ys)), 2):
        for e, f in itertools.combinations(range(len(ds)), 2):
            if total(SH, a, b, c, d, e, f) > 0: continue
            n = (b-a+1)*(d-c+1)*(f-e+1)
            fr = total(SO, a, b, c, d, e, f) / n
            if fr < float(sys.argv[2]): continue
            if len(sys.argv) > 3 and not (xs[a] <= 0.645 and xs[b] >= 0.735 and ys[c] <= -0.199 and ys[d] >= -0.141 and ds[e] <= -12 and ds[f] >= 6): continue
            dx, dy, dd = xs[b]-xs[a], ys[d]-ys[c], ds[f]-ds[e]
            res.append((dx*dy*dd, dx*dy, dd, fr, (xs[a], xs[b], ys[c], ys[d], ds[e], ds[f])))
print("boxes", len(res))
for span in (22, 30, 37, 45, 52, 60):
    sel = [r for r in res if r[2] >= span - 0.1]
    if not sel: print("yaw span >=", span, "none"); continue
    for r in sorted(sel, key=lambda r: (r[0], r[3]), reverse=True)[:3]:
        print("span>=%d vol %.2f area %.4f yawspan %.1f okfrac %.3f box %s" % (span, r[0], r[1], r[2], r[3], r[4]))
print("fail by reason", collections.Counter(r[6] for r in rows).most_common())
