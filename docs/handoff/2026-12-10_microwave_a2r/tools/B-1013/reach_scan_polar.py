"""#1013 kinematic pre-scan (CPU, one thread): which microwave poses let the right arm push the open door shut.

Door / body geometry is read off the ForgeCAD source physics layer (microwave frame, origin bottom centre, front -Y).
Only a pre-scan: capsule vs box clearance, no dynamics.
"""
import json
import math
import sys

import numpy as np

import workstation as ws

HINGE = np.array([-0.232, -0.162])          # door joint, xy in microwave frame
DOOR_LEN, DOOR_Y = 0.366, (-0.018, 0.010)   # door local extent along width / thickness (outer face at -0.018)
DOOR_Z = (0.025, 0.2665)
BODY_LO = np.array([-0.240, -0.180, 0.0])
BODY_HI = np.array([0.240, 0.180, 0.280])
RIGHT, LEFT = np.array([0.0, -0.28, 0.0]), np.array([0.0, 0.28, 0.0])
THETAS = (100.0, 80.0, 60.0, 45.0, 30.0, 15.0, 1.0)
STARTS = (100.0, 80.0, 60.0, 45.0)
CHOICES = [(rho, z, pitch) for rho in (0.22, 0.31) for z in (0.15, 0.235) for pitch in (0.0, 35.0, 60.0)]
SEGS = ((1, 2, 0.040), (2, 3, 0.035), (3, 4, 0.030), (4, 5, 0.030), (5, 6, 0.035), (6, 7, 0.012))
RETREAT_N, RETREAT_UP = 0.15, 0.06


def door_axes(theta_deg):
    t = math.radians(theta_deg)
    return np.array([math.cos(t), -math.sin(t), 0.0]), np.array([math.sin(t), math.cos(t), 0.0])


def rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def seg_points(link_pts, trim_tip=True):
    """(N, K, 3) samples and (K,) radii along the arm; the last 3 cm before the TCP is the contact patch."""
    pts, rad = [], []
    for a, b, r in SEGS:
        pa, pb = link_pts[:, a], link_pts[:, b]
        end = 1.0
        if b == 7 and trim_tip:
            end = 0.6
        for t in np.linspace(0.0, end, 5):
            pts.append(pa + (pb - pa) * t)
            rad.append(r)
    return np.stack(pts, axis=1), np.array(rad)


def clearance(local, radii, theta_deg):
    """Per-row min distance of arm samples (microwave frame) from the body box and the door slab at theta."""
    d, n = door_axes(theta_deg)
    rel = local - np.array([HINGE[0], HINGE[1], 0.0])
    s, u, z = rel @ d, rel @ n, local[..., 2]
    door = np.sqrt(np.maximum(np.maximum(-s, s - DOOR_LEN), 0.0) ** 2
                   + np.maximum(np.maximum(DOOR_Y[0] - u, u - DOOR_Y[1]), 0.0) ** 2
                   + np.maximum(np.maximum(DOOR_Z[0] - z, z - DOOR_Z[1]), 0.0) ** 2)
    body = np.linalg.norm(np.maximum(np.maximum(BODY_LO - local, local - BODY_HI), 0.0), axis=-1)
    return (np.minimum(door, body) - radii).min(axis=-1)


def footprint_ok(centre, yaw, theta_deg):
    xs, ys = np.meshgrid(np.linspace(BODY_LO[0], BODY_HI[0], 13), np.linspace(BODY_LO[1], BODY_HI[1], 9))
    body = np.stack([xs.ravel(), ys.ravel()], 1)
    d, _ = door_axes(theta_deg)
    door = HINGE + np.linspace(0, DOOR_LEN, 12)[:, None] * d[:2]
    pts = np.concatenate([body, door]) @ rz(yaw)[:2, :2].T + centre
    if (pts[:, 0] < 0.0).any():
        return False
    return all((np.linalg.norm(pts - b[:2], axis=1) >= 0.15).all() for b in (RIGHT, LEFT))


def contact(theta_deg, rho, z, pitch_deg):
    """Contact point on the outer face and TCP rotation (approach = push direction pitched down), microwave frame."""
    d, n = door_axes(theta_deg)
    p = np.array([HINGE[0], HINGE[1], z]) + rho * d + (DOOR_Y[0] - 0.004) * n
    a = math.radians(pitch_deg)
    zax = math.cos(a) * n + math.sin(a) * np.array([0.0, 0.0, -1.0])
    xax = d - np.dot(d, zax) * zax
    xax /= np.linalg.norm(xax)
    return p, np.column_stack([xax, np.cross(zax, xax), zax])


def ik_batch(pos, rot, seed_rng):
    """pos (M,3) in right-base frame, rot (M,3,3); returns ok (M,), q (M,6)."""
    lo = ws.PIPERX_JOINT_LIMITS[:, 0] + 0.05
    hi = ws.PIPERX_JOINT_LIMITS[:, 1] - 0.05
    m = len(pos)
    ok = np.zeros(m, bool)
    qout = np.zeros((m, 6))
    bearing = np.arctan2(pos[:, 1], pos[:, 0])
    for trial in range(6):
        todo = np.flatnonzero(~ok)
        if not len(todo):
            break
        flip = np.diag([-1.0, -1.0, 1.0]) if trial % 2 else np.eye(3)
        if trial < 2:
            q0 = np.tile(np.array(ws.RIGHT_HOME_Q), (len(todo), 1))
            q0[:, 0] = bearing[todo]
        else:
            q0 = seed_rng.uniform(lo, hi, (len(todo), 6))
            q0[:, 0] = np.clip(bearing[todo], lo[0], hi[0])
        for i in range(0, len(todo), 20000):
            ids = todo[i:i + 20000]
            q, good, _, _ = ws._dls_ik_batch(pos[ids], rot[ids] @ flip, q0[i:i + 20000], lo, hi, iters=60,
                                             pos_tol=3e-3, rot_tol=0.05, refine_iters=20)
            ok[ids[good]] = True
            qout[ids[good]] = q[good]
    return ok, qout


def main(out):
    rng = np.random.default_rng(0)
    home = ws.fk_piperx_links(np.array([ws.RIGHT_HOME_Q]), base_pos=RIGHT)[2]
    home_l = ws.fk_piperx_links(np.array([ws.LEFT_HOME_Q]), base_pos=LEFT)[2]
    print("right home tcp", home[0, 7].round(3).tolist())
    poses, starts = [], []
    polar = []
    for r in np.arange(0.60, 0.901, 0.025):
        for brg in np.arange(-60.0, 60.1, 7.5):
            for rel in np.arange(-90.0, -9.9, 5.0):
                x = float(r * math.cos(math.radians(brg)))
                y = float(-0.28 + r * math.sin(math.radians(brg)))
                yaw = math.radians(rel + brg)
                c, R = np.array([x, y]), rz(yaw)
                good = []
                for th in STARTS:
                    if not footprint_ok(c, yaw, th):
                        continue
                    clear = True
                    for arm in (home, home_l):
                        pts, rad = seg_points(arm, trim_tip=False)
                        local = (pts - np.array([x, y, 0.0])) @ R
                        clear &= bool(clearance(local, rad, th)[0] > 0.02)
                    if clear:
                        good.append(th)
                if good:
                    poses.append((x, y, yaw))
                    starts.append(good)
                    polar.append((round(float(r), 3), float(brg), float(rel)))
    print("poses passing footprint + home clearance:", len(poses))
    P, T = len(poses), len(THETAS)
    # feas[pose, choice, theta]; theta index T is the retreat pose after closing
    feas = np.zeros((P, len(CHOICES), T + 1), bool)
    for ci, (rho, z, pitch) in enumerate(CHOICES):
        for ti, th in enumerate(list(THETAS) + [None]):
            deg = 1.0 if th is None else th
            p, rot = contact(deg, rho, z, pitch)
            if th is None:
                _, n = door_axes(deg)
                p = p - RETREAT_N * n + np.array([0.0, 0.0, RETREAT_UP])
            Rs = np.stack([rz(yaw) for _, _, yaw in poses])
            org = np.array([[x, y, 0.0] for x, y, _ in poses])
            pw = org + Rs @ p
            rw = Rs @ rot
            local_pos = pw - RIGHT
            near = np.linalg.norm(local_pos - np.array([0, 0, 0.12]), axis=1) < 0.85
            ids = np.flatnonzero(near)
            ok, q = ik_batch(local_pos[ids], rw[ids], rng)
            ids, q = ids[ok], q[ok]
            if not len(ids):
                continue
            _, _, lpts, _ = ws.fk_piperx_links(q, base_pos=RIGHT)
            pts, rad = seg_points(lpts)
            local = np.einsum("nkj,njl->nkl", pts - org[ids][:, None, :], Rs[ids])
            good = (clearance(local, rad, deg) > -0.004) & (lpts[:, 2:7, 2].min(axis=1) > 0.03)
            feas[ids[good], ci, ti] = True
        print("choice", ci, CHOICES[ci], "per-theta feasible", feas[:, ci].sum(0).tolist(), flush=True)
    rows = []
    for i, (x, y, yaw) in enumerate(poses):
        ok_starts, best = [], {}
        for th in starts[i]:
            need = [t for t, a in enumerate(THETAS) if a <= th] + [T]
            hit = np.flatnonzero(feas[i][:, need].all(axis=1))
            if len(hit):
                ok_starts.append(th)
                best[th] = int(hit[0])
        rows.append(dict(polar=polar[i], x=round(float(x), 3), y=round(float(y), 3), yaw_deg=round(math.degrees(yaw)),
                         starts_checked=starts[i], starts_ok=ok_starts, choice=best))
    json.dump(dict(choices=CHOICES, thetas=THETAS, rows=rows), open(out, "w"))
    for th in STARTS:
        sel = [r for r in rows if th in r["starts_ok"]]
        print(f"start {th}: feasible poses {len(sel)} / {sum(th in r['starts_checked'] for r in rows)}")
    full = [r for r in rows if len(r["starts_ok"]) == len(STARTS)]
    print("all four starts:", len(full))
    for k, name in enumerate(("r", "bearing", "rel_yaw")):
        vals = sorted({r["polar"][k] for r in full})
        print(name, {v: sum(r["polar"][k] == v for r in full) for v in vals})


if __name__ == "__main__":
    main(sys.argv[1])
