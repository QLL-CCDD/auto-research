import sys, glob, numpy as np
KEY = sys.argv[2] if len(sys.argv) > 2 else "sweep"
d = [np.load(f) for f in sorted(glob.glob(sys.argv[1] + "/part*.npz"))]
P = np.concatenate([x["poses"] for x in d]); S = np.concatenate([x[KEY] for x in d])
press = np.concatenate([x["press"] for x in d]); ret = np.concatenate([x["retreat"] for x in d])
starts = d[0]["starts"]
XS = np.round(np.arange(0.58, 0.8401, 0.02), 3); YS = np.round(np.arange(-0.40, 0.0601, 0.02), 3); W = np.round(np.arange(-138.0, -47.9, 6.0), 1)
full = np.zeros((len(XS), len(YS), len(W)))          # fraction of the 5 door starts that pass (0 = static fail)
stat = np.zeros_like(full, bool)
for p, s, pr, r in zip(P, S, press, ret):
    i, j, k = np.argmin(abs(XS - p[0])), np.argmin(abs(YS - p[1])), np.argmin(abs(W - p[2]))
    stat[i, j, k] = True
    full[i, j, k] = s.mean() if (pr and r) else 0.0
core = [(i, j, k) for i, x in enumerate(XS) for j, y in enumerate(YS) for k, w in enumerate(W) if .64 <= x <= .74 and -.20 <= y <= -.14 and -102 <= w <= -83]
print("static-ok", stat.sum(), "all-5 ok", (full == 1).sum(), ">=0.8", (full >= .79).sum())
print("v2 core: static", np.mean([stat[c] for c in core]).round(2), "mean frac", np.mean([full[c] for c in core]).round(2), "all5", np.mean([full[c] == 1 for c in core]).round(2), "any", np.mean([full[c] > 0 for c in core]).round(2))
for k, w in enumerate(W):
    print(f"yaw {w:6.0f}  static {stat[:,:,k].sum():3d}  all5 {(full[:,:,k]==1).sum():3d}  >=3/5 {(full[:,:,k]>=.59).sum():3d}")
# largest boxes containing the v2 core: every cell static-ok; maximise volume subject to mean frac / min frac
res = []
ci = lambda a, v: int(np.argmin(abs(a - v)))
ilo, ihi, jlo, jhi, klo, khi = ci(XS, .64), ci(XS, .74), ci(YS, -.20), ci(YS, -.14), ci(W, -102), ci(W, -84)
cum = lambda a: np.pad(a.cumsum(0).cumsum(1).cumsum(2), ((1, 0),) * 3)
def box(c, a, b, e, f, g, h):
    return (c[b+1,f+1,h+1] - c[a,f+1,h+1] - c[b+1,e,h+1] - c[b+1,f+1,g] + c[a,e,h+1] + c[a,f+1,g] + c[b+1,e,g] - c[a,e,g])
cs, cf, ca, c1 = cum(stat * 1.0), cum(full), cum((full > 0) * 1.0), cum((full >= .59) * 1.0)
for a in range(ilo + 1):
  for b in range(ihi, len(XS)):
    for e in range(jlo + 1):
      for f in range(jhi, len(YS)):
        for g in range(klo + 1):
          for h in range(khi, len(W)):
            n = (b-a+1)*(f-e+1)*(h-g+1)
            if box(cs, a,b,e,f,g,h) < n - .5: continue
            area = (XS[b]-XS[a])*(YS[f]-YS[e]); dy = W[h]-W[g]
            res.append((area*dy, area, dy, box(cf,a,b,e,f,g,h)/n, box(ca,a,b,e,f,g,h)/n, box(c1,a,b,e,f,g,h)/n, (XS[a],XS[b]), (YS[e],YS[f]), (W[g],W[h])))
for thr in (0.9, 0.8, 0.7, 0.6):
    for need_yaw in (0, 42, 60):
        ok = [r for r in res if r[3] >= thr and r[2] >= need_yaw]
        if not ok: print("mean>=", thr, "yaw>=", need_yaw, "none"); continue
        r = max(ok)
        print(f"mean>={thr} yawspan>={need_yaw}: x {r[6]} y {r[7]} yaw {r[8]} mean {r[3]:.2f} any {r[4]:.2f} >=3/5 {r[5]:.2f} area x{r[1]/0.006:.1f}")
# non-nested view: biggest all-static boxes regardless of the v2 core, by yaw span
print("--- boxes need not contain v2")
allr = []
for a in range(len(XS)):
  for b in range(a+2, len(XS)):
    for e in range(len(YS)):
      for f in range(e+3, len(YS)):
        for g in range(len(W)):
          for h in range(g+3, len(W)):
            n = (b-a+1)*(f-e+1)*(h-g+1)
            if box(cs, a,b,e,f,g,h) < n - .5: continue
            area=(XS[b]-XS[a])*(YS[f]-YS[e]); dy=W[h]-W[g]
            allr.append((area*dy, area, dy, box(cf,a,b,e,f,g,h)/n, (XS[a],XS[b]), (YS[e],YS[f]), (W[g],W[h])))
for thr in (0.9, 0.75):
    for need in (36, 60):
        ok=[r for r in allr if r[3]>=thr and r[2]>=need]
        if ok:
            r=max(ok); print(f"free mean>={thr} yawspan>={need}: x {r[4]} y {r[5]} yaw {r[6]} mean {r[3]:.2f} area x{r[1]/0.006:.1f}")
