"""Success by oven pose / door start of harness runs; then the largest C2-ok boxes containing v2 with their success."""
import glob, math, os, sys
import numpy as np
import torch

rows = []
for d in sys.argv[2:]:
    s = torch.load(os.path.join(d, "start_snapshot.pt"), map_location="cpu", weights_only=False)
    root, q, valid = s["rows"]["extra/art/oven/root"], s["rows"]["extra/art/oven/q"], s["valid"]
    for i in range(s["num_envs"]):
        f = os.path.join(d, "logs", f"env_{i:03d}.log")
        if not os.path.exists(f):
            hits = glob.glob(os.path.join(d, "logs", f"env_*{i}.log"))
            f = next(h for h in hits if int(os.path.basename(h)[4:-4]) == i)
        txt = open(f).read()
        w, x, y, z = (float(v) for v in root[i, 3:7])
        yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        rows.append((float(root[i, 0]), float(root[i, 1]), yaw, math.degrees(float(q[i].max())), "outcome: success" in txt, bool(valid[i])))
A = np.array(rows, float)
A = A[A[:, 5] > 0]
X, Y, W, D, S = A[:, 0], A[:, 1], A[:, 2], A[:, 3], A[:, 4]
print("n", len(A), "success", S.mean().round(3))
for name, v, edges in (("x", X, np.arange(0.64, 0.9001, 0.04)), ("y", Y, np.arange(-0.52, -0.079, 0.055)), ("yaw", W, np.arange(-126, -59, 9)), ("door", D, np.arange(45, 101, 11))):
    print(name, " ".join(f"{a:.2f}..{b:.2f} {int(S[(v>=a)&(v<b)].sum())}/{int(((v>=a)&(v<b)).sum())}" for a, b in zip(edges[:-1], edges[1:])))
# largest C2-ok boxes (static check on a grid) and their sim success
sys.path.insert(0, "a2r")
exec(open(sys.argv[1]).read().split("def main(")[0].replace("sys.path.insert(0, sys.argv[1])", ""))
XG = np.round(np.arange(0.64, 0.9001, 0.02), 3); YG = np.round(np.arange(-0.56, -0.079, 0.04), 3); WG = np.round(np.arange(-108, -59.9, 6), 1)
st = np.array([[[static_ok(x, y, math.radians(w)) for w in WG] for y in YG] for x in XG])
cands = []
for a in range(len(XG)):
    for b in range(a + 3, len(XG)):
        for e in range(len(YG)):
            for f in range(e + 2, len(YG)):
                for g in range(len(WG)):
                    for h in range(g + 3, len(WG)):
                        if not st[a:b+1, e:f+1, g:h+1].all():
                            continue
                        m = (X >= XG[a]) & (X <= XG[b]) & (Y >= YG[e]) & (Y <= YG[f]) & (W >= WG[g]) & (W <= WG[h])
                        n = int(m.sum())
                        if n < 25:
                            continue
                        area, dw = (XG[b] - XG[a]) * (YG[f] - YG[e]), WG[h] - WG[g]
                        cands.append((area * dw / (0.006 * 18), area / 0.006, dw, int(S[m].sum()) / n, n, XG[a], XG[b], YG[e], YG[f], WG[g], WG[h]))
for thr in (0.95, 0.92, 0.9, 0.87):
    good = [c for c in cands if c[3] >= thr]
    for c in sorted(good, reverse=True)[:3]:
        print(f"sr>={thr}: x {c[5]}..{c[6]} y {c[7]}..{c[8]} yaw {c[9]}..{c[10]} ({c[2]:.0f} deg) area x{c[1]:.1f} vol x{c[0]:.1f} sr {c[3]:.3f} n {c[4]}")
