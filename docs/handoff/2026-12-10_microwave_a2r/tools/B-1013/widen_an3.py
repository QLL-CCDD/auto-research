import sys, glob, numpy as np
d = [np.load(f) for f in sorted(glob.glob(sys.argv[1] + "/part*.npz"))]
P = np.concatenate([x["poses"] for x in d])
press = np.concatenate([x["press"] & x["retreat"] for x in d])
XS = np.round(np.arange(0.48, 0.8801, 0.04), 3); YS = np.round(np.arange(-0.64, 0.0801, 0.04), 3); W = np.round(np.arange(-157.5, -44.9, 7.5), 1)
stat = np.zeros((len(XS), len(YS), len(W)))
F = {k: np.zeros_like(stat) for k in ("sweep", "loose")}
S = {k: np.concatenate([x[k] for x in d]) for k in F}
for n, p in enumerate(P):
    c = (np.argmin(abs(XS - p[0])), np.argmin(abs(YS - p[1])), np.argmin(abs(W - p[2])))
    stat[c] = 1
    for k in F:
        F[k][c] = S[k][n].mean() * press[n]
cum = lambda a: np.pad(a.cumsum(0).cumsum(1).cumsum(2), ((1, 0),) * 3)
def box(c, a, b, e, f, g, h):
    return (c[b+1,f+1,h+1] - c[a,f+1,h+1] - c[b+1,e,h+1] - c[b+1,f+1,g] + c[a,e,h+1] + c[a,f+1,g] + c[b+1,e,g] - c[a,e,g])
cs = cum(stat); cf = {k: cum(F[k]) for k in F}; ca = cum((F["loose"] > 0) * 1.0)
res = []
for a in range(len(XS)):
  for b in range(a+1, len(XS)):
    for e in range(len(YS)):
      for f in range(e+1, len(YS)):
        for g in range(len(W)):
          for h in range(g+2, len(W)):
            n = (b-a+1)*(f-e+1)*(h-g+1)
            if box(cs, a,b,e,f,g,h) < n - .5: continue
            ar = (XS[b]-XS[a])*(YS[f]-YS[e]); dy = W[h]-W[g]
            res.append((ar*dy, ar, dy, box(cf["loose"],a,b,e,f,g,h)/n, box(cf["sweep"],a,b,e,f,g,h)/n, box(ca,a,b,e,f,g,h)/n,
                        (float(XS[a]),float(XS[b])), (float(YS[e]),float(YS[f])), (float(W[g]),float(W[h]))))
for thr in (0.9, 0.8, 0.7):
    for need in (30, 60):
        ok = [r for r in res if r[3] >= thr and r[2] >= need]
        for key, label in ((lambda r: r[0], "vol"), (lambda r: r[1], "area")):
            if ok:
                r = max(ok, key=key)
                print(f"loose>={thr} yaw>={need} max-{label}: x {r[6]} y {r[7]} yaw {r[8]} loose {r[3]:.2f} full {r[4]:.2f} any {r[5]:.2f} area x{r[1]/0.006:.1f}")
