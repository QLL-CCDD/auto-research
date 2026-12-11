"""Which hand orientations reach the door top edge (straddle or not), over the placement corners. CPU only."""
import itertools
import math
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from a2r.benchmark.bimanual_rl.harness.kinematics import PiperXKinematics

kin = PiperXKinematics(base_pos=(0.0, -0.28, 0.0))
H = np.array([-0.232, -0.162])
MARGIN = 0.04
UP = np.array([0, 0, 1.0])


def Rz(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def hand(a, cl):
    z = a / np.linalg.norm(a)
    x = cl - (cl @ z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def ik(pos, rot):
    r = kin.solve_ik(pos, rot, num_restarts=5, max_iters=120,
                     accept_fn=lambda q: bool(np.all(q > kin.q_min + MARGIN) and np.all(q < kin.q_max - MARGIN)))
    return r["success"]


PLACE = [(0.62, -0.14, 0), (0.57, -0.11, -12), (0.57, -0.17, 12), (0.67, -0.11, 12), (0.67, -0.17, -12)]
THETA = {9: 0.345, 30: 0.34, 55: 0.32, 92: 0.30}


def pose(x0, y0, d, deg, r, t, z):
    R = Rz(math.radians(-90 + d))
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    p = np.array([x0, y0, 0]) + R @ np.array([H[0] + c * r + s * t, H[1] - s * r + c * t, z])
    along = R @ [c, -s, 0]
    inward = R @ [s, c, 0]
    return p, along, inward


def count(deg, r, t, z, orient):
    n = 0
    for x0, y0, d in PLACE:
        p, along, inward = pose(x0, y0, d, deg, r, t, z)
        if not any(ik(p, rot) for rot in orient(p, along, inward)):
            return n
        n += 1
    return n


def edge(pitch, yaw):
    """Hand pointing at the free edge toward the hinge (yawed toward inward by ``yaw``), closing across the slab."""
    def f(p, along, inward):
        h = -math.cos(math.radians(yaw)) * along + math.sin(math.radians(yaw)) * inward
        a = math.cos(math.radians(pitch)) * h - math.sin(math.radians(pitch)) * UP
        return [hand(a, s * inward) for s in (1, -1)]
    return f


def push(tilt):
    """Closed hand behind the inner face, fingers leaning away from the right base."""
    def f(p, along, inward):
        u = p - np.array([0, -0.28, 0]); u[2] = 0; u /= np.linalg.norm(u)
        a = -math.cos(math.radians(tilt)) * UP + math.sin(math.radians(tilt)) * u
        return [hand(a, s * c) for c in (along, inward) for s in (1, -1)]
    return f


for deg in (9, 20, 30, 40, 50):
    for z in (0.12, 0.18, 0.22):
        good = [(p, y) for p, y in itertools.product((0, 20, 40), (0, 20, -20)) if count(deg, 0.35, -0.004, z, edge(p, y)) == 5]
        print(f"edge theta {deg} z {z}: {len(good)} {good}", flush=True)
for deg in (30, 40, 50, 65, 80, 95):
    for z in (0.18, 0.24):
        good = [t for t in (15, 30, 45, 60) if count(deg, 0.29, 0.030, z, push(t)) == 5]
        print(f"push theta {deg} z {z}: {good}", flush=True)
