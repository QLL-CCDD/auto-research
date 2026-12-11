import sys, glob, numpy as np
exec(open("widen_an.py").read().split("for thr in (0.9, 0.8")[0])
best = {}
for r in res:
    span = round(float(r[2]))
    if span not in best or r[1] > best[span][1]:
        best[span] = r
for s in sorted(best):
    r = best[s]
    print(f"nest yawspan {s:3d}: x {tuple(map(float,r[6]))} y {tuple(map(float,r[7]))} yaw {tuple(map(float,r[8]))} kin-mean {r[3]:.2f} any {r[4]:.2f} area x{r[1]/0.006:.1f}")
# static boundary: allowed yaw interval at each v2 corner
for x in (0.64, 0.74):
    for y in (-0.20, -0.14):
        i, j = int(np.argmin(abs(XS - x))), int(np.argmin(abs(YS - y)))
        ok = W[stat[i, j]]
        print("corner", x, y, "static yaw", float(ok.min()), float(ok.max()))
