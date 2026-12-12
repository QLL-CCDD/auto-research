import math, itertools, sys
import numpy as np
H = np.array([-0.232, -0.162])
# door slab and body footprint in the oven frame (collider extents)
DOOR = np.array([[-0.008, -0.018], [0.366, -0.018], [0.366, 0.010], [-0.008, 0.010]])   # (r, t) about the hinge
BODY = np.array([[-0.24, -0.186], [0.24, -0.186], [0.24, 0.18], [-0.24, 0.18]])
BASES = {"L": np.array([0.0, 0.28]), "R": np.array([0.0, -0.28])}

def seg(p, a, b):
    ab = b - a; s = np.clip((p - a) @ ab / (ab @ ab), 0, 1); return np.linalg.norm(p - a - s * ab)

def poly(p, P):
    return min(seg(p, P[i], P[(i + 1) % len(P)]) for i in range(len(P)))

def dist(x0, y0, yaw, base, degs):
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    o = np.array([x0, y0]); best = poly(BASES[base], o + BODY @ R.T)
    for d in degs:
        th = math.radians(d); c, s = math.cos(th), math.sin(th)
        Q = np.array([[H[0] + c * r + s * t, H[1] - s * r + c * t] for r, t in DOOR])
        best = min(best, poly(BASES[base], o + Q @ R.T))
    return best

DEGS = np.arange(0, 100.5, 1.0)

def worst(xr, yr, dr, n=5, degs=DEGS):
    out = {}
    for b in "LR":
        out[b] = min((dist(x, y, math.radians(-90 + d), b, degs), (round(x, 3), round(y, 3), d))
                     for x in np.linspace(*xr, n) for y in np.linspace(*yr, n) for d in np.linspace(*dr, n))
    return out

if __name__ == "__main__":
    print("current", worst((0.57, 0.67), (-0.17, -0.11), (-12, 12)))
    for xr in ((0.57, 0.67), (0.59, 0.69), (0.60, 0.70)):
        for yr in ((-0.17, -0.11), (-0.18, -0.12), (-0.19, -0.13), (-0.17, -0.13)):
            for dr in ((-12, 12), (-6, 12), (-3, 12), (0, 12), (-8, 8), (0, 15), (-5, 10)):
                w = worst(xr, yr, dr, n=3)
                if w["L"][0] >= 0.1505 and w["R"][0] >= 0.1505:
                    print("OK", xr, yr, dr, "L %.3f R %.3f" % (w["L"][0], w["R"][0]))
