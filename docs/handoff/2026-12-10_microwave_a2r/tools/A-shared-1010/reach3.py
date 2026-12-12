"""Right-arm IK coverage of the microwave group's key points over a placement grid (CPU, a few processes)."""
import itertools, math, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, sys.argv[1])
from a2r.benchmark.bimanual_rl.harness.kinematics import PiperXKinematics

H = np.array([-0.232, -0.162]); UP = np.array([0, 0, 1.0]); MARGIN = 0.04
kin = None

def init():
    global kin
    kin = PiperXKinematics(base_pos=(0.0, -0.28, 0.0))

def hand(a, c):
    z = a / np.linalg.norm(a); x = c - (c @ z) * z; x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])

def ik(p, R):
    r = kin.solve_ik(p, R, num_restarts=5, max_iters=120,
                     accept_fn=lambda q: bool(np.all(q > kin.q_min + MARGIN) and np.all(q < kin.q_max - MARGIN)))
    return r["success"]

def evaluate(pose):
    x0, y0, d = pose
    psi = math.radians(-90 + d)
    R = np.array([[math.cos(psi), -math.sin(psi), 0], [math.sin(psi), math.cos(psi), 0], [0, 0, 1]])
    p0 = np.array([x0, y0, 0.0])
    w = lambda v: p0 + R @ np.asarray(v, float)
    fwd, side = R[:, 1], R[:, 0]

    def press(face):
        for pitch in (10, 0, 20, 30):
            a = math.cos(math.radians(pitch)) * fwd - math.sin(math.radians(pitch)) * UP
            for s in (1, -1):
                rot = hand(a, s * side)
                if ik(w(face) - 0.05 * fwd, rot) and ik(w(face) + 0.006 * fwd, rot):
                    return True
        return False

    def door(deg, r, t, z):
        th = math.radians(deg); c, s = math.cos(th), math.sin(th)
        return w([H[0] + c * r + s * t, H[1] - s * r + c * t, z]), R @ [c, -s, 0], R @ [s, c, 0]

    def edge(deg, standoff):
        for z in (0.12, 0.105, 0.14):
            p, along, inward = door(deg, 0.35, -0.004, z)
            for pitch, yaw in itertools.product((40, 45, 30), (20, 12, 28)):
                flat = -math.cos(math.radians(yaw)) * along + math.sin(math.radians(yaw)) * inward
                a = math.cos(math.radians(pitch)) * flat - math.sin(math.radians(pitch)) * UP
                for s in (1, -1):
                    rot = hand(a, s * inward)
                    if ik(p, rot) and (not standoff or ik(p - 0.055 * rot[:, 2], rot)):
                        return True
        return False

    def push(deg, t, z):
        p, along, inward = door(deg, 0.29, t, z)
        radial = p - np.array([0, -0.28, p[2]]); radial /= np.linalg.norm(radial)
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

    checks = [
        ("button", lambda: press([0.188, -0.186, 0.0737])),
        ("start", lambda: press([0.2027, -0.181, 0.1528])),
        ("edge9", lambda: edge(9, True)), ("edge25", lambda: edge(25, False)), ("edge40", lambda: edge(40, False)),
        ("behind40", lambda: push(40, 0.075, 0.18) and push(40, 0.075, 0.33)),
        ("push65", lambda: push(65, 0.018, 0.18)), ("push95", lambda: push(95, 0.018, 0.18)),
        ("cavity", lambda: all(cavity(v) for v in ([-0.0615, -0.24, 0.16], [-0.0615, -0.12, 0.15], [-0.0615, -0.055, 0.125]))),
    ]
    for name, f in checks:
        if not f():
            return pose, name
    return pose, ""

if __name__ == "__main__":
    import collections
    if sys.argv[2] == "extend":
        old = {tuple(l.split(",")[:3]) for l in open("reach3.csv")}
        xs = np.round(np.arange(0.56, 0.801, 0.02), 3); ys = np.round(np.arange(-0.36, -0.039, 0.02), 3); ds = range(-42, 31, 6)
        poses = [(float(x), float(y), int(d)) for x in xs for y in ys for d in ds]
        poses = [p for p in poses if (str(p[0]), str(p[1]), str(p[2])) not in old]
        out, mode = "reach3.csv", "a"
    else:      # random samples inside boxes "x0,x1,y0,y1,d0,d1"
        rng = np.random.default_rng(0)
        poses = []
        for spec in sys.argv[2:]:
            b = [float(v) for v in spec.split(",")]
            poses += [(rng.uniform(b[0], b[1]), rng.uniform(b[2], b[3]), rng.uniform(b[4], b[5])) for _ in range(400)]
        out, mode = "reach3_rand.csv", "w"
    with Pool(24, initializer=init) as pool:
        res = pool.map(evaluate, poses, chunksize=4)
    with open(out, mode) as fh:
        for (x, y, d), f in res:
            fh.write(f"{x},{y},{d},{f}\n")
    if sys.argv[2] == "extend":
        print(len(res), collections.Counter(f for _p, f in res).most_common())
    else:
        for i, spec in enumerate(sys.argv[2:]):
            part = res[400 * i: 400 * (i + 1)]
            c = collections.Counter(f for _p, f in part)
            print(spec, "ik_coverage", c[""] / len(part), c.most_common(5))
