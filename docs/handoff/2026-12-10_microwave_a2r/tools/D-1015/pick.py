"""Largest placement boxes in (root x, root y, yaw deviation) from the scan, by feasible share."""
import itertools, numpy as np
d = np.load("../scan2.npz")
xs, ys, yaws, ok = d["xs"], d["ys"], d["yaws"], (d["codes"] == "ok")
S = np.zeros([n + 1 for n in ok.shape]); S[1:, 1:, 1:] = ok.cumsum(0).cumsum(1).cumsum(2)
def count(a, b, c, e, f, g):
    t = 0
    for i, x in enumerate((b, a)):
        for j, y in enumerate((e, c)):
            for k, z in enumerate((g, f)):
                t += (-1) ** (i + j + k) * S[x, y, z]
    return t
best = {}
nx, ny, nz = ok.shape
for a in range(nx):
  for b in range(a + 2, nx + 1):
    for c in range(ny):
      for e in range(c + 2, ny + 1):
        for f in range(nz):
          for g in range(f + 2, nz + 1):
            n = (b - a) * (e - c) * (g - f)
            frac = count(a, b, c, e, f, g) / n
            dx, dy, dz = xs[b-1] - xs[a], ys[e-1] - ys[c], yaws[g-1] - yaws[f]
            if frac < 0.92 or dz < 30: continue
            area = dx * dy
            for min_yaw in (30, 45, 60, 75):
                if dz >= min_yaw:
                    key = (min_yaw, frac >= 0.97)
                    if key not in best or area > best[key][0]:
                        best[key] = (area, frac, xs[a], xs[b-1], ys[c], ys[e-1], yaws[f], yaws[g-1])
for k, v in sorted(best.items()):
    print("min_yaw", k[0], "strict" if k[1] else "92%", "area %.4f frac %.3f x[%.2f,%.2f] y[%.2f,%.2f] dyaw[%.1f,%.1f]" % v)
print("ok share by yaw", {float(y): int(ok[:, :, k].sum()) for k, y in enumerate(yaws)})
