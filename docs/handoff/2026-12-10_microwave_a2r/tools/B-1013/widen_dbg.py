import glob, numpy as np
exec(open("widen_an.py").read().split("# largest boxes")[0])
sw = np.zeros((len(XS), len(YS), len(W), 5), bool); pr3 = np.zeros_like(stat); r3 = np.zeros_like(stat)
for p, s, pr, r in zip(P, S, press, ret):
    i, j, k = np.argmin(abs(XS - p[0])), np.argmin(abs(YS - p[1])), np.argmin(abs(W - p[2]))
    sw[i, j, k] = s; pr3[i, j, k] = pr; r3[i, j, k] = r
print("core sweep per start", np.mean([sw[c] for c in core], 0).round(2), "press", np.mean([pr3[c] for c in core]).round(2), "retreat", np.mean([r3[c] for c in core]).round(2))
ci = lambda a, v: int(np.argmin(abs(a - v)))
box = np.ix_(range(ci(XS,.64), ci(XS,.74)+1), range(ci(YS,-.21), ci(YS,-.13)+1), range(ci(W,-102), ci(W,-84)+1))
bad = np.argwhere(~stat[box])
print("static-bad in rounded core box", len(bad), [(XS[box[0].ravel()[i]], YS[box[1].ravel()[j]], W[box[2].ravel()[k]]) for i, j, k in bad][:12])
# static-ok map per (x, y) over a yaw span
for lo, hi in ((-114, -60), (-102, -72)):
    sel = (W >= lo) & (W <= hi)
    print(f"yaw {lo}..{hi}: rows x, cols y {YS[0]}..{YS[-1]}  (# static ok all yaws; digit = tenths of mean press*sweep)")
    for i, x in enumerate(XS):
        line = ""
        for j, y in enumerate(YS):
            if not stat[i, j, sel].all(): line += " ."
            else: line += " %d" % min(9, int(10 * (sw[i, j, sel].mean(1) * pr3[i, j, sel]).mean()))
        print(f"{x:.2f}{line}")
