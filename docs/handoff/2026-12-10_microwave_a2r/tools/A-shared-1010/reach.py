"""Reachability of the microwave placement for the right arm (button, door pull, cavity), CPU only."""
import itertools
import math
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from a2r.benchmark.bimanual_rl.harness.kinematics import PiperXKinematics
from a2r.benchmark.bimanual_rl import workstation as W

kin = PiperXKinematics(base_pos=(0.0, -0.28, 0.0))
left = PiperXKinematics(base_pos=(0.0, 0.28, 0.0))
H = np.array([-0.232, -0.162])
MARGIN = 0.04


def Rz(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def hand(approach, closing):
    z = approach / np.linalg.norm(approach)
    x = closing - (closing @ z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def ik(pos, rot, seed=None):
    r = kin.solve_ik(pos, rot, q_seed=seed, num_restarts=6, max_iters=150,
                     accept_fn=lambda q: bool(np.all(q > kin.q_min + MARGIN) and np.all(q < kin.q_max - MARGIN)))
    return r["q"] if r["success"] else None


def door_local(theta, r, t, z):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([H[0] + c * r + s * t, H[1] - s * r + c * t, z])


def evaluate(x0, y0, yaw):
    R = Rz(yaw)
    p0 = np.array([x0, y0, 0.0])
    w = lambda v: p0 + R @ np.asarray(v, float)
    fwd, side, up = R @ [0, 1, 0], R @ [1, 0, 0], np.array([0, 0, 1.0])
    out = {}
    # button: closed fingertips straight into the front face
    for pitch in (10, 0, 20, 30):
        p = math.radians(pitch)
        a = math.cos(p) * fwd - math.sin(p) * up
        ok = False
        for cl in (side, -side):
            rot = hand(a, cl)
            if ik(w([0.188, -0.236, 0.0737]), rot) is not None and ik(w([0.188, -0.180, 0.0737]), rot) is not None:
                ok = True
                break
        if ok:
            break
    out["button"] = ok
    # door: fingers behind the inner face near the free edge, from above
    pulls = []
    for deg, r in ((9, 0.33), (25, 0.32), (45, 0.30), (65, 0.29), (92, 0.28)):
        th = math.radians(deg)
        pos = w(door_local(th, r, 0.022, 0.235))
        along = R @ [math.cos(th), -math.sin(th), 0]       # hinge -> free edge
        normal = R @ [math.sin(th), math.cos(th), 0]       # outer face -> inner face
        found = False
        for tilt, lean in [(0, along)] + [(t, v) for t in (20, 35, 50) for v in (-normal, along, -along, normal)]:
            tl = math.radians(tilt)
            a = -math.cos(tl) * up - math.sin(tl) * lean   # lean: from the wrist side, horizontally
            for cl in (along, -along, normal, -normal):
                if abs(cl @ a) > 0.9:
                    continue
                if ik(pos, hand(a, cl)) is not None:
                    found = f"{tilt}{'N' if lean @ normal < -0.5 else 'n' if lean @ normal > 0.5 else 'a' if lean @ along > 0 else 'A'}"
                    break
            if found:
                break
        pulls.append(found)
    out["pull"] = pulls
    # cavity: horizontal-ish hand holding a bowl rim, turntable centre
    cav = []
    for loc in ([-0.0615, -0.24, 0.16], [-0.0615, -0.12, 0.15], [-0.0615, -0.055, 0.125]):
        found = False
        for pitch in (20, 10, 35, 0, 45):
            p = math.radians(pitch)
            a = math.cos(p) * fwd - math.sin(p) * up
            for cl in (side, -side, up, -up):
                if abs(cl @ a) > 0.9:
                    continue
                if ik(w(loc), hand(a, cl)) is not None:
                    found = True
                    break
            if found:
                break
        cav.append(found)
    out["cavity"] = cav
    # door sweep vs the left base column and the idle left arm at Home
    pts = np.array([w(door_local(math.radians(d), r, 0.0, z)) for d in range(0, 101, 4)
                    for r in np.linspace(0.02, 0.366, 12) for z in (0.03, 0.15, 0.266)])
    out["base_l"] = float(np.min(np.linalg.norm(pts[:, :2] - [0, 0.28], axis=1)))
    out["base_r"] = float(np.min(np.linalg.norm(pts[:, :2] - [0, -0.28], axis=1)))
    links = left.link_transforms(np.array(W.LEFT_HOME_Q))
    lp = [t[:3, 3] for t in links.values()]
    lp += [(a + b) / 2 for a, b in zip(lp, lp[1:])]
    out["home_l"] = float(min(np.min(np.linalg.norm(pts - q, axis=1)) for q in lp))
    return out


if __name__ == "__main__":
    xs = [float(v) for v in sys.argv[2].split(",")]
    ys = [float(v) for v in sys.argv[3].split(",")]
    yaws = [float(v) for v in sys.argv[4].split(",")]
    for x0, y0, d in itertools.product(xs, ys, yaws):
        o = evaluate(x0, y0, math.radians(-90 + d))
        b = lambda v: "".join("1" if q else "." for q in v)
        g = lambda v: ",".join(str(q) if q else "." for q in v)
        print(f"x {x0:.2f} y {y0:+.2f} dyaw {d:+4.0f} button {int(o['button'])} pull {g(o['pull'])} cav {b(o['cavity'])} "
              f"baseL {o['base_l']:.3f} baseR {o['base_r']:.3f} homeL {o['home_l']:.3f}", flush=True)
