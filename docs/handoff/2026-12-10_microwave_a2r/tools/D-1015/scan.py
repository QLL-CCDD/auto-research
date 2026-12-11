"""CPU reachability / clearance scan for #1015: right arm pressing START, door closed. Remote machines only."""
import itertools, math, sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, sys.argv[1])
from a2r.benchmark.bimanual_rl.harness.kinematics import PiperXKinematics
from a2r.benchmark.bimanual_rl import workstation as W

right = PiperXKinematics(base_pos=(0.0, -0.28, 0.0))
left = PiperXKinematics(base_pos=(0.0, 0.28, 0.0))
UP = np.array([0.0, 0.0, 1.0])
LO, HI = np.array([-0.242, -0.188, 0.0]), np.array([0.242, 0.182, 0.295])   # closed oven, own frame
KEY = np.array([0.2027, -0.184, 0.1538])
BASES = np.array([[0.0, 0.28], [0.0, -0.28]])
MARGIN = 0.06


def Rz(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def hand(out, tan, pitch, side, flip):
    c, s = math.cos(side), math.sin(side)
    z = (c * -out + s * np.cross(UP, -out)) * math.cos(pitch) - UP * math.sin(pitch)
    z /= np.linalg.norm(z)
    x = flip * (c * tan + s * np.cross(UP, tan))
    x -= (x @ z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def box_dist(pts, p0, R):
    loc = (pts - p0) @ R
    return np.linalg.norm(np.maximum(np.maximum(LO - loc, loc - HI), 0.0), axis=1)


def arm_points(kin, q, drop):
    p = [t[:3, 3] for t in kin.link_transforms(np.asarray(q)).values()]
    p = p[:len(p) - drop] if drop else p
    return np.array(p + [(a + b) / 2 for a, b in zip(p, p[1:])])


def footprint(p0, R):
    """(distance of each base axis to the footprint rectangle, min corner x)"""
    d = []
    for b in BASES:
        loc = R[:2, :2].T @ (b - p0[:2])
        d.append(float(np.linalg.norm(np.maximum(np.maximum(LO[:2] - loc, loc - HI[:2]), 0.0))))
    corners = np.array([p0[:2] + R[:2, :2] @ np.array([i, j]) for i in (LO[0], HI[0]) for j in (LO[1], HI[1])])
    return min(d), float(corners[:, 0].min())


N_LINKS = len(right.link_transforms(np.array(W.RIGHT_HOME_Q)))
LEFT_HOME = arm_points(left, W.LEFT_HOME_Q, 0)
RIGHT_HOME = arm_points(right, W.RIGHT_HOME_Q, 0)


def ik(pos, rot, seed=None):
    r = right.solve_ik(pos, rot, q_seed=seed, num_restarts=4, max_iters=100,
                       accept_fn=lambda q: bool(np.all(q > right.q_min + MARGIN) and np.all(q < right.q_max - MARGIN)))
    return r["q"] if r["success"] else None


def evaluate(pose):
    x0, y0, dyaw = pose
    yaw = -math.pi / 2 + math.radians(dyaw)
    R, p0 = Rz(yaw), np.array([x0, y0, 0.001])
    base_d, corner_x = footprint(p0, R)
    if base_d < 0.15 or corner_x < 0.0:
        return pose, "footprint"
    if box_dist(LEFT_HOME, p0, R).min() < 0.05 or box_dist(RIGHT_HOME, p0, R).min() < 0.05:
        return pose, "home"
    key = p0 + R @ KEY
    out, tan = -R[:, 1], R[:, 0]
    if np.linalg.norm(key - [0.0, -0.28, 0.12]) > 0.68:
        return pose, "reach"
    for pitch, side, flip in itertools.product((20, 0, 35), (0, -20, 20, -35, 35), (1.0, -1.0)):
        rot = hand(out, tan, math.radians(pitch), math.radians(side), flip)
        q = ik(key - 0.06 * rot[:, 2], rot)
        if q is None:
            continue
        ok = True
        for pos in (key + 0.003 * rot[:, 2], key + 0.125 * out + 0.03 * UP):
            q2 = ik(pos, rot, q)
            if q2 is None or box_dist(arm_points(right, q2, 3), p0, R).min() < 0.035:
                ok = False
                break
        if ok and box_dist(arm_points(right, q, 3), p0, R).min() >= 0.035:
            return pose, "ok"
    return pose, "ik"


if __name__ == "__main__":
    xs = np.round(np.arange(0.30, 0.801, 0.04), 3)
    ys = np.round(np.arange(-0.62, 0.041, 0.04), 3)
    yaws = np.arange(-60.0, 60.1, 7.5)
    poses = list(itertools.product(xs, ys, yaws))
    print("links", N_LINKS, "poses", len(poses), flush=True)
    grid = {}
    with Pool(int(sys.argv[3])) as pool:
        for i, (pose, why) in enumerate(pool.imap_unordered(evaluate, poses, chunksize=8)):
            grid[pose] = why
            if i % 500 == 0:
                print(i, flush=True)
    codes = np.array([[[grid[(x, y, d)] for d in yaws] for y in ys] for x in xs])
    np.savez(sys.argv[2], xs=xs, ys=ys, yaws=yaws, codes=codes)
    print({k: int((codes == k).sum()) for k in ("ok", "footprint", "home", "reach", "ik")}, flush=True)
