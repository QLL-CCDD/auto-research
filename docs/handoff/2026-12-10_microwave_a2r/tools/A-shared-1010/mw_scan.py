"""Placement scan of the shared microwave: C2 clearance, right-arm IK at a task's key points with a sphere collision
check against the oven, idle left arm vs the swinging door. CPU only (run on a remote machine, not usc-jhy).

    python mw_scan.py <repo> --task open_door [--procs 24] [--out scan.csv]       # grid
    python mw_scan.py <repo> --task open_door --box x0,x1,y0,y1,d0,d1 ...         # 600 random poses per box

``d`` is the oven yaw offset in degrees from "front facing the robot" (world yaw -90 deg). CSV columns:
x, y, d, c2_left_m, c2_right_m, home_left_m, fail ("" = every key point solved collision-free).
Add a task by adding its key points to ``checks`` and its door angles to ``DOOR_DEGS``.
"""
import argparse
import collections
import itertools
import json
import math
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

DOOR_DEGS = {"open_door": (0, 100), "put_bowl": (88, 92), "close_door": (45, 100), "press_start": (0, 1)}
H = np.array([-0.232, -0.162])
UP = np.array([0.0, 0.0, 1.0])
MARGIN = 0.04
# door slab (r, t) about the hinge and body footprint, oven frame (collider extents)
DOOR = np.array([[-0.008, -0.018], [0.366, -0.018], [0.366, 0.010], [-0.008, 0.010]])
BODY = np.array([[-0.24, -0.186], [0.24, -0.186], [0.24, 0.18], [-0.24, 0.18]])
BODY_BOX = (np.array([-0.24, -0.150, 0.0]), np.array([0.24, 0.18, 0.28]))      # shell behind the door plane
BASES = {"L": np.array([0.0, 0.28]), "R": np.array([0.0, -0.28])}
kin = left = spheres = home_pts = None
TASK = "open_door"


def init(repo, task):
    global kin, left, spheres, home_pts, TASK
    sys.path.insert(0, repo)
    from a2r.benchmark.bimanual_rl import workstation as W
    from a2r.benchmark.bimanual_rl.harness.kinematics import PiperXKinematics

    TASK = task
    kin = PiperXKinematics(base_pos=(0.0, -0.28, 0.0))
    left = PiperXKinematics(base_pos=(0.0, 0.28, 0.0))
    raw = json.loads((pathlib.Path(repo) / "a2r/benchmark/bimanual_rl/harness/piperx_link_spheres.json").read_text())
    table = raw.get("links", raw.get("spheres", raw))
    spheres = {k: [(np.asarray(s["center"] if isinstance(s, dict) else s[:3], float),
                    float(s["radius"] if isinstance(s, dict) else s[3])) for s in v]
               for k, v in table.items() if isinstance(v, list)}
    home_pts = place_spheres(left, np.array(W.LEFT_HOME_Q))


def place_spheres(k, q):
    out = []
    for link, T in k.link_transforms(q).items():
        for c, r in spheres.get(link, ()):
            out.append((link, T[:3, :3] @ c + T[:3, 3], r))
    return out


def seg(p, a, b):
    ab = b - a
    s = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
    return np.linalg.norm(p - a - s * ab)


def poly(p, P):
    return min(seg(p, P[i], P[(i + 1) % len(P)]) for i in range(len(P)))


def door_corners(deg):
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    return np.array([[H[0] + c * r + s * t, H[1] - s * r + c * t] for r, t in DOOR])


def evaluate(pose):
    x0, y0, d = pose
    psi = math.radians(-90 + d)
    R = np.array([[math.cos(psi), -math.sin(psi), 0], [math.sin(psi), math.cos(psi), 0], [0, 0, 1]])
    p0 = np.array([x0, y0, 0.0])
    lo, hi = DOOR_DEGS[TASK]
    degs = np.arange(lo, hi + 0.5, 3.0)
    quads = [p0[:2] + door_corners(g) @ R[:2, :2].T for g in degs]
    body = p0[:2] + BODY @ R[:2, :2].T
    c2 = {k: min([poly(b, body)] + [poly(b, q) for q in quads]) for k, b in BASES.items()}
    # idle left arm (Home) vs the door slab over the same angles
    home = 9.0
    for link, c, r in home_pts:
        if c[2] - r > 0.28:
            continue
        home = min(home, min(poly(c[:2], q) for q in quads) - r)
    row = [x0, y0, d, round(float(c2["L"]), 3), round(float(c2["R"]), 3), round(float(home), 3)]
    if min(c2.values()) < 0.15 or x0 < 0.0:
        return row + ["c2"]
    if home < 0.01:
        return row + ["left_home"]

    def w(v):
        return p0 + R @ np.asarray(v, float)

    fwd, side = R[:, 1], R[:, 0]

    def free(q, hand_free):
        """No arm sphere inside the oven shell (the hand itself is exempt where it touches the oven by design)."""
        for link, c, r in place_spheres(kin, q):
            if not hand_free and link not in ("link2", "link3", "link4", "link5"):
                continue
            loc = R.T @ (c - p0)
            gap = np.linalg.norm(loc - np.clip(loc, *BODY_BOX))
            if gap < r - 0.005 or c[2] < r - 0.015 and link in ("link4", "link5"):
                return False
        return True

    def ik(p, rot, hand_free=False):
        res = kin.solve_ik(p, rot, num_restarts=5, max_iters=120,
                           accept_fn=lambda q: bool(np.all(q > kin.q_min + MARGIN) and np.all(q < kin.q_max - MARGIN))
                           and free(q, hand_free))
        return res["success"]

    def hand(a, c):
        z = a / np.linalg.norm(a)
        x = c - (c @ z) * z
        x /= np.linalg.norm(x)
        return np.column_stack([x, np.cross(z, x), z])

    def press(face):
        for pitch, turn in itertools.product((10, 0, 20, 30), (0, 20, -20)):
            flat = math.cos(math.radians(turn)) * fwd + math.sin(math.radians(turn)) * side
            a = math.cos(math.radians(pitch)) * flat - math.sin(math.radians(pitch)) * UP
            for s in (1, -1):
                rot = hand(a, s * side)
                if ik(w(face) - 0.05 * a, rot, True) and ik(w(face) + 0.006 * a, rot):
                    return True
        return False

    def door(deg, r, t, z):
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        return w([H[0] + c * r + s * t, H[1] - s * r + c * t, z]), R @ [c, -s, 0], R @ [s, c, 0]

    def edge(deg, standoff):
        for z in (0.12, 0.105, 0.14, 0.18, 0.09):
            p, along, inward = door(deg, 0.35, -0.004, z)
            for pitch, yaw in itertools.product((40, 45, 30, 55, 20), (20, 12, 28, 40, 4)):
                flat = -math.cos(math.radians(yaw)) * along + math.sin(math.radians(yaw)) * inward
                a = math.cos(math.radians(pitch)) * flat - math.sin(math.radians(pitch)) * UP
                for s in (1, -1):
                    rot = hand(a, s * inward)
                    if ik(p, rot) and (not standoff or ik(p - 0.055 * rot[:, 2], rot)):
                        return True
        return False

    def push(deg, t, z):
        for radius, dz in itertools.product((0.29, 0.23, 0.34), (0.0, -0.06, 0.05)):
            p, along, inward = door(deg, radius, t, z + dz if z < 0.3 else z)
            radial = p - np.array([0, -0.28, p[2]])
            radial /= np.linalg.norm(radial)
            for tilt in (30, 45, 15, 60):
                a = -math.cos(math.radians(tilt)) * UP + math.sin(math.radians(tilt)) * radial
                for c in (along, -along, inward, -inward):
                    if ik(p, hand(a, c)):
                        return True
        return False

    def cavity(loc):
        for pitch in (20, 10, 35, 0, 45):
            a = math.cos(math.radians(pitch)) * fwd - math.sin(math.radians(pitch)) * UP
            for c in (side, -side, UP, -UP):
                if abs(c @ a) < 0.9 and ik(w(loc), hand(a, c)):
                    return True
        return False

    checks = {
        "open_door": [
            ("button", lambda: press([0.188, -0.186, 0.0737])),
            ("edge9", lambda: edge(9, True)), ("edge25", lambda: edge(25, False)), ("edge40", lambda: edge(40, False)),
            ("behind40", lambda: push(40, 0.075, 0.18) and push(40, 0.075, 0.33)),
            ("push65", lambda: push(65, 0.018, 0.18)), ("push88", lambda: push(89, 0.018, 0.18))],
        "put_bowl": [("cavity", lambda: all(cavity(v) for v in (
            [-0.0615, -0.24, 0.16], [-0.0615, -0.12, 0.15], [-0.0615, -0.055, 0.125])))],
        "close_door": [("push65", lambda: push(65, -0.04, 0.18)), ("push95", lambda: push(95, -0.04, 0.18))],
        "press_start": [("start", lambda: press([0.2027, -0.181, 0.1528]))],
    }[TASK]
    for name, f in checks:
        if not f():
            return row + [name]
    return row + [""]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--task", default="open_door", choices=sorted(DOOR_DEGS))
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--out", default="scan.csv")
    ap.add_argument("--box", action="append", default=[], help="x0,x1,y0,y1,d0,d1")
    args = ap.parse_args()
    if args.box:
        rng = np.random.default_rng(0)
        poses = []
        for spec in args.box:
            b = [float(v) for v in spec.split(",")]
            poses += [(rng.uniform(b[0], b[1]), rng.uniform(b[2], b[3]), rng.uniform(b[4], b[5])) for _ in range(600)]
    else:
        poses = [(round(float(x), 3), round(float(y), 3), float(d))
                 for x in np.arange(0.36, 0.841, 0.03) for y in np.arange(-0.62, 0.101, 0.03)
                 for d in np.arange(-60.0, 60.1, 7.5)]
    with Pool(args.procs, initializer=init, initargs=(args.repo, args.task)) as pool:
        res = pool.map(evaluate, poses, chunksize=4)
    with open(args.out, "w") as fh:
        for row in res:
            fh.write(",".join(str(v) for v in row) + "\n")
    if args.box:
        for i, spec in enumerate(args.box):
            part = res[600 * i: 600 * (i + 1)]
            c = collections.Counter(r[-1] for r in part)
            print(spec, "ok", round(c[""] / len(part), 3), "min_c2_L", min(r[3] for r in part), "min_c2_R",
                  min(r[4] for r in part), c.most_common(6))
    else:
        print(len(res), collections.Counter(r[-1] for r in res).most_common())
