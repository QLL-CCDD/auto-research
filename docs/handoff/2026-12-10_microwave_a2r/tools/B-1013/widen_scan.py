"""#1013: how far can the oven pose (x, y, yaw) be widened?  CPU, one thread per process.
Usage: widen_scan.py <code root> <out.npz> <part> <n_parts>.
A pose passes door start theta0 when the expert's own contact candidates (joint margin 0.12) give: sweep standoff +
over-the-top waypoint + the closing arc down to 32 deg; a press contact from 32 to 1 deg; the retreat point.
Static: C2 (body + door 45-100 deg >= 0.15 m from both bases) and >= 2 cm to both arms at Home."""
import math
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from a2r.benchmark.bimanual_rl import workstation as ws

HINGE = np.array([-0.232, -0.162, 0.0])
FACE, TIP = -0.018, 0.008
DOOR_LEN, DOOR_Y, DOOR_Z = 0.366, (-0.018, 0.010), (0.025, 0.2665)
LO, HI = np.array([-0.24, -0.18, 0.0]), np.array([0.24, 0.18, 0.28])
RIGHT, LEFT = np.array([0.0, -0.28, 0.0]), np.array([0.0, 0.28, 0.0])
SWEEP = ((0.15, 0.265, 10, 90), (0.15, 0.265, 10, 115), (0.22, 0.265, 10, 90), (0.15, 0.265, 30, 90), (0.15, 0.265, 10, 70))
PRESS = ((0.36, 0.19, 30, 45), (0.31, 0.19, 30, 45), (0.22, 0.12, 30, 45), (0.15, 0.245, 30, 45), (0.22, 0.15, 0, 0))
SEGS = ((1, 2, 0.040), (2, 3, 0.035), (3, 4, 0.030), (4, 5, 0.030), (5, 6, 0.035), (6, 7, 0.012))
STARTS = (45.0, 60.0, 75.0, 90.0, 100.0)
XS = np.round(np.arange(0.58, 0.8401, 0.02), 3)
YS = np.round(np.arange(-0.40, 0.0601, 0.02), 3)
YAWS = np.round(np.arange(-138.0, -47.9, 6.0), 1)       # nominal -93; v2 is -102..-84
UP = np.array([0.0, 0.0, 1.0])


def axes(deg):
    t = math.radians(deg)
    return np.array([math.cos(t), -math.sin(t), 0.0]), np.array([math.sin(t), math.cos(t), 0.0])


def contact(deg, c, off=0.0, height=None):
    rho, z, pitch, swing = c
    d, n = axes(deg)
    p = HINGE + rho * d + (FACE - TIP - off) * n + (z if height is None else height) * UP
    a, b = math.radians(pitch), math.radians(swing)
    flat = math.cos(b) * n - math.sin(b) * d
    zax = math.cos(a) * flat - math.sin(a) * UP
    xax = np.cross(UP, flat)
    xax /= np.linalg.norm(xax)
    return p, np.column_stack([xax, np.cross(zax, xax), zax])


def rz(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def arm_points(lpts, trim):
    pts, rad = [], []
    for a, b, r in SEGS:
        end = 0.6 if (b == 7 and trim) else 1.0
        for t in np.linspace(0.0, end, 5):
            pts.append(lpts[:, a] + (lpts[:, b] - lpts[:, a]) * t)
            rad.append(r)
    return np.stack(pts, 1), np.array(rad)


def clearance(local, rad, deg):
    d, n = axes(deg)
    rel = local - HINGE
    s, u, z = rel @ d, rel @ n, local[..., 2]
    door = np.sqrt(np.maximum(np.maximum(-s, s - DOOR_LEN), 0) ** 2 + np.maximum(np.maximum(DOOR_Y[0] - u, u - DOOR_Y[1]), 0) ** 2
                   + np.maximum(np.maximum(DOOR_Z[0] - z, z - DOOR_Z[1]), 0) ** 2)
    body = np.linalg.norm(np.maximum(np.maximum(LO - local, local - HI), 0), axis=-1)
    return (np.minimum(door, body) - rad).min(-1)


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
    return np.linalg.norm(p - a - np.outer(t, ab) if np.ndim(t) else p - a - t * ab, axis=-1)


def static_ok(x, y, w):
    R, o = rz(w), np.array([x, y, 0.0])
    lb = lambda base: R.T @ (base - o)
    for base in (RIGHT, LEFT):
        b = lb(base)
        if np.linalg.norm(np.maximum(np.maximum(LO[:2] - b[:2], b[:2] - HI[:2]), 0)) < 0.15:
            return False
        for deg in np.arange(45.0, 100.1, 2.5):
            d, n = axes(deg)
            a = HINGE[:2] + n[:2] * 0.0 + d[:2] * 0.0
            e = HINGE[:2] + d[:2] * DOOR_LEN
            ab = e - a
            t = min(max(float((b[:2] - a) @ ab / (ab @ ab)), 0.0), 1.0)
            if np.linalg.norm(b[:2] - a - t * ab) - 0.014 < 0.15:
                return False
    for pts, rad in HOME:
        local = (pts - o) @ R
        if any(clearance(local, rad, deg)[0] < 0.02 for deg in (45.0, 60.0, 75.0, 90.0, 100.0)):
            return False
    return True


HOME = [arm_points(ws.fk_piperx_links(np.array([q]), base_pos=b)[2], False)
        for q, b in ((ws.RIGHT_HOME_Q, RIGHT), (ws.LEFT_HOME_Q, LEFT))]
RNG = np.random.default_rng(0)


def ik(pos, rot):
    lo, hi = ws.PIPERX_JOINT_LIMITS[:, 0] + 0.12, ws.PIPERX_JOINT_LIMITS[:, 1] - 0.12
    ok, qo = np.zeros(len(pos), bool), np.zeros((len(pos), 6))
    for trial in range(6):
        todo = np.flatnonzero(~ok)
        if not len(todo):
            break
        q0 = np.tile(np.array(ws.RIGHT_HOME_Q), (len(todo), 1)) if trial < 2 else RNG.uniform(lo, hi, (len(todo), 6))
        q0[:, 0] = np.clip(np.arctan2(pos[todo, 1], pos[todo, 0]), lo[0], hi[0])
        flip = np.diag([-1.0, -1.0, 1.0]) if trial % 2 else np.eye(3)
        # both signs of the closing axis are separate candidates, so no flip: the sign is fixed per candidate
        q, good, _, _ = ws._dls_ik_batch(pos[todo], rot[todo], q0, lo, hi, iters=60, pos_tol=3e-3, rot_tol=0.05, refine_iters=20)
        ok[todo[good]] = True
        qo[todo[good]] = q[good]
    return ok, qo


def main(out, part, n_parts):
    yaws = YAWS[part::n_parts]
    poses = [(x, y, w) for w in yaws for x in XS for y in YS if static_ok(x, y, math.radians(w))]
    P = len(poses)
    print("poses passing C2 + Home clearance:", P, flush=True)
    Rs = np.stack([rz(math.radians(w)) for *_, w in poses])
    org = np.array([[x, y, 0.0] for x, y, _ in poses])
    flipm = np.diag([-1.0, -1.0, 1.0])

    def query(mask, deg, c, sign, clear=True, **kw):
        """mask (P,) -> feasible (P,) for one contact candidate."""
        res = np.zeros(P, bool)
        ids = np.flatnonzero(mask)
        if not len(ids):
            return res
        p, rot = contact(deg, c, **kw)
        if sign < 0:
            rot = rot @ flipm
        pw = org[ids] + Rs[ids] @ p - RIGHT
        near = np.linalg.norm(pw - np.array([0, 0, 0.12]), axis=1) < 0.85
        ids, pw = ids[near], pw[near]
        if not len(ids):
            return res
        ok, q = ik(pw, Rs[ids] @ rot)
        ids, q = ids[ok], q[ok]
        if len(ids) and clear:
            lpts = ws.fk_piperx_links(q, base_pos=RIGHT)[2]
            pts, rad = arm_points(lpts, True)
            local = np.einsum("nkj,njl->nkl", pts - org[ids][:, None], Rs[ids])
            ids = ids[(clearance(local, rad, deg) > -0.008) & (lpts[:, 2:7, 2].min(1) > 0.03)]
        res[ids] = True
        return res

    every = np.ones(P, bool)
    sweep = np.zeros((P, len(STARTS)), bool)
    loose = np.zeros((P, len(STARTS)), bool)
    for c in SWEEP:
        for sign in (1, -1):
            arc = {32.0: query(every, 32.0, c, sign)}
            arc[40.0] = query(arc[32.0], 40.0, c, sign)
            for i, th in enumerate(STARTS):
                alive = ~sweep[:, i] & arc[32.0] & (arc[40.0] | (th < 40))
                for mid in (60.0, 80.0):
                    if mid < th:
                        if mid not in arc:
                            arc[mid] = query(arc[40.0], mid, c, sign)
                        alive &= arc[mid]
                alive = query(alive, th, c, sign)
                alive = query(alive, th, c, sign, clear=False, off=0.05)
                # what the expert needs at the least (it falls back to a partial plan): standoff + contact here + 32 deg
                near32 = ~loose[:, i] & arc[32.0]
                loose[:, i] |= query(query(near32, th, c, sign, clear=False), th, c, sign, clear=False, off=0.05)
                top = query(alive, th, c, sign, clear=False, off=0.05, height=0.36)
                top |= query(alive & ~top, th, c, sign, clear=False, off=0.05, height=0.32)
                sweep[:, i] |= top
            print("sweep", c, sign, sweep.sum(0).tolist(), flush=True)
    press = np.zeros(P, bool)
    for c in PRESS:
        for sign in (1, -1):
            a = query(~press, 1.0, c, sign)
            a = query(a, 32.0, c, sign)
            press |= query(a, 32.0, c, sign, clear=False, off=0.05)
            print("press", c, sign, int(press.sum()), flush=True)
    # retreat: 0.18 m in front of the closed face, lifted
    retreat = np.zeros(P, bool)
    for c in PRESS:
        for sign in (1, -1):
            for off, z in ((0.17, c[1] + 0.06), (0.17, c[1] + 0.09), (0.18, c[1] + 0.03)):
                retreat |= query(~retreat, 1.0, c, sign, clear=False, off=off, height=z)
    np.savez(out, loose=loose, poses=np.array(poses), sweep=sweep, press=press, retreat=retreat, starts=np.array(STARTS))
    print("done", P, "sweep per start", sweep.sum(0).tolist(), "press", int(press.sum()), "retreat", int(retreat.sum()))


main(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
