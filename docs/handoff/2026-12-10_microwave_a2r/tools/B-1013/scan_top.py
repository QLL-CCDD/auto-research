"""#1013: over-the-top entry + sweep arc with joint margin, at the series poses (CPU, one thread)."""
import itertools, math, sys
import numpy as np
import workstation as ws
import reach_scan_1013 as R

MARGIN = 0.12
DOORS = (100.0, 90.0, 80.0, 70.0, 60.0, 50.0)
ARC = (100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 32.0)
CHOICES = list(itertools.product((0.15, 0.22, 0.30), (0.265,), (10.0, 30.0, 55.0, 75.0), (45.0, 70.0, 90.0, 115.0)))


def contact(theta, rho, z, pitch, swing, off=0.0, height=None):
    d, n = R.door_axes(theta)
    p = np.array([R.HINGE[0], R.HINGE[1], z if height is None else height]) + rho * d + (R.DOOR_Y[0] - 0.008 - off) * n
    a, b = math.radians(pitch), math.radians(swing)
    flat = math.cos(b) * n - math.sin(b) * d
    zax = math.cos(a) * flat - math.sin(a) * np.array([0.0, 0.0, 1.0])
    xax = np.cross(np.array([0.0, 0.0, 1.0]), flat)
    xax /= np.linalg.norm(xax)
    return p, np.column_stack([xax, np.cross(zax, xax), zax])


def ik(pos, rot, rng):
    lo, hi = ws.PIPERX_JOINT_LIMITS[:, 0] + MARGIN, ws.PIPERX_JOINT_LIMITS[:, 1] - MARGIN
    m = len(pos)
    ok = np.zeros(m, bool)
    for trial in range(6):
        todo = np.flatnonzero(~ok)
        if not len(todo):
            break
        flip = np.diag([-1.0, -1.0, 1.0]) if trial % 2 else np.eye(3)
        q0 = np.tile(np.array(ws.RIGHT_HOME_Q), (len(todo), 1)) if trial < 2 else rng.uniform(lo, hi, (len(todo), 6))
        q0[:, 0] = np.clip(np.arctan2(pos[todo, 1], pos[todo, 0]), lo[0], hi[0])
        q, good, _, _ = ws._dls_ik_batch(pos[todo], rot[todo] @ flip, q0, lo, hi, iters=60, pos_tol=3e-3, rot_tol=0.05,
                                         refine_iters=20)
        ok[todo[good]] = True
    return ok


def main():
    print("limits", np.round(ws.PIPERX_JOINT_LIMITS, 2).tolist())
    rng = np.random.default_rng(0)
    poses = [(x, y, math.radians(w)) for x in (0.57, 0.62, 0.67) for y in (-0.17, -0.14, -0.11) for w in (-102, -90, -78)]
    P, C = len(poses), len(CHOICES)
    Rs = np.stack([R.rz(w) for *_, w in poses])
    org = np.array([[x, y, 0.0] for x, y, _ in poses])

    def feas(fn):
        cp = [fn(*c) for c in CHOICES]
        p = np.stack([c[0] for c in cp]); rot = np.stack([c[1] for c in cp])
        pw = (org[:, None] + np.einsum("pij,cj->pci", Rs, p)).reshape(-1, 3) - R.RIGHT
        rw = np.einsum("pij,cjk->pcik", Rs, rot).reshape(-1, 3, 3)
        out = np.zeros(P * C, bool)
        ids = np.flatnonzero(np.linalg.norm(pw - np.array([0, 0, 0.12]), axis=1) < 0.85)
        out[ids] = ik(pw[ids], rw[ids], rng)
        return out.reshape(P, C)

    arc = {th: feas(lambda *c, th=th: contact(th, *c)) for th in ARC}
    for th in ARC:
        print(f"contact at {th}: poses with any {int(arc[th].any(1).sum())}/{P}", flush=True)
    best = {}
    for th in DOORS:
        entry = {}
        for name, kw in (("stand", dict(off=0.05)), ("top_out36", dict(off=0.05, height=0.36)), ("top_out32", dict(off=0.05, height=0.32)),
                         ("top_in36", dict(off=-0.09, height=0.37))):
            entry[name] = feas(lambda *c, kw=kw, th=th: contact(th, *c, **kw))
            print(f"  door {th} {name}: {int(entry[name].any(1).sum())}/{P}", flush=True)
        need_arc = np.logical_and.reduce([arc[a] for a in ARC if a <= th])
        top = entry["top_out36"] | entry["top_out32"]
        full = entry["stand"] & top & need_arc
        here = entry["stand"] & top & arc[th]
        best[th] = (full, here)
        print(f"door {th}: stand+top+whole-arc {int(full.any(1).sum())}/{P}; stand+top+contact-here {int(here.any(1).sum())}/{P}"
              f"; stand+here without top {int((entry['stand'] & arc[th]).any(1).sum())}/{P}", flush=True)
    for th in DOORS:
        full, here = best[th]
        order = np.argsort(-full.sum(0))[:3]
        print(th, "top full choices", [(CHOICES[c], int(full[:, c].sum())) for c in order])
    allfull = np.stack([best[t][0] for t in DOORS]).sum(0)
    order = np.argsort(-allfull.sum(0))[:5]
    print("best overall", [(CHOICES[c], allfull[:, c].tolist() and int(allfull[:, c].sum())) for c in order])


main()
