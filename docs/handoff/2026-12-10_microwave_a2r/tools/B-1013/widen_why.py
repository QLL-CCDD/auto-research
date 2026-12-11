import sys, math, numpy as np
src = open("widen_scan.py").read().split("def main(")[0]
sys.argv = ["x", sys.argv[1]]
exec(src)
def why(x, y, w):
    R, o = rz(math.radians(w)), np.array([x, y, 0.0])
    out = []
    for name, base in (("R", RIGHT), ("L", LEFT)):
        b = R.T @ (base - o)
        body = np.linalg.norm(np.maximum(np.maximum(LO[:2] - b[:2], b[:2] - HI[:2]), 0))
        ds = []
        for deg in np.arange(45.0, 100.1, 2.5):
            d, n = axes(deg); a = HINGE[:2]; ab = d[:2] * DOOR_LEN
            t = min(max(float((b[:2] - a) @ ab / (ab @ ab)), 0.0), 1.0)
            ds.append((np.linalg.norm(b[:2] - a - t * ab) - 0.014, deg))
        m = min(ds)
        out.append(f"base{name} body {body:.3f} door {m[0]:.3f}@{m[1]:.0f}")
    for name, (pts, rad) in zip(("homeR", "homeL"), HOME):
        local = (pts - o) @ R
        m = min((clearance(local, rad, deg)[0], deg) for deg in (45.0, 60.0, 75.0, 90.0, 100.0))
        out.append(f"{name} {m[0]:.3f}@{m[1]:.0f}")
    print(f"x {x} y {y} yaw {w}: " + "; ".join(out))
for p in ((0.64,-0.20,-78),(0.64,-0.14,-72),(0.74,-0.20,-60),(0.64,-0.25,-93),(0.74,-0.25,-93),(0.74,-0.08,-93),(0.62,-0.17,-93),(0.64,-0.10,-93),(0.80,-0.30,-60)):
    why(*p)
