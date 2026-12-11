import math, numpy as np
from c2 import dist
xs = np.round(np.arange(0.50, 0.805, 0.02), 3)
ys = np.round(np.arange(-0.32, 0.005, 0.02), 3)
ds = np.arange(-30, 31, 3)
degs = np.arange(0, 100.5, 2.0)
L = np.zeros((len(xs), len(ys), len(ds))); R = L.copy()
for i, x in enumerate(xs):
    for j, y in enumerate(ys):
        for k, d in enumerate(ds):
            yaw = math.radians(-90 + d)
            L[i, j, k] = dist(x, y, yaw, "L", degs); R[i, j, k] = dist(x, y, yaw, "R", degs)
    print("x", x, "done", flush=True)
np.savez("c2grid.npz", xs=xs, ys=ys, ds=ds, L=L, R=R)
F = (L >= 0.152) & (R >= 0.152)
print("feasible fraction", F.mean().round(3))
for d in (-24, -12, 0, 12, 24):
    k = list(ds).index(d)
    print("dyaw", d, "(rows x, cols y %.2f..%.2f)" % (ys[0], ys[-1]))
    for i, x in enumerate(xs):
        print(" %.2f " % x + "".join("#" if F[i, j, k] else ("L" if L[i, j, k] < 0.152 else "R") for j in range(len(ys))))
