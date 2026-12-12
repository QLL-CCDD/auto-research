import sys, math, itertools, collections
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, sys.argv[3]); sys.path.insert(0, '.')
import scan_oven as S

def one(a):
    (px, py, yaw), th, psi, side = a
    S.TH, S.PSI = math.radians(th), math.radians(psi)
    pl = S.planner_at(np.array([px, py]), math.radians(yaw)); s = S.scene(px, py)
    tt = np.array([px - 0.0005, py + 0.0615]); mouth = np.array([px - 0.2355, py + 0.0615])
    def pose(c, z):
        h = np.array([math.cos(S.PSI), math.sin(S.PSI), 0.0]); lat = np.array([-h[1], h[0], 0.0])
        ap = math.cos(S.TH) * h - np.array([0, 0, math.sin(S.TH)]); x = side * lat
        x = x * math.cos(S.PHI * -side) + np.cross(ap, x) * math.sin(S.PHI * -side)
        return np.array([c[0], c[1], z + 0.049]) + side * 0.0605 * lat, np.stack([x, np.cross(ap, x), ap], axis=1)
    pm, R = pose(mouth, 0.0816); ph, _ = pose(tt, 0.0816); pp, _ = pose(tt, 0.0636)
    q = None
    for p0, p1 in ((pm, ph), (ph, pp), (pp, ph), (ph, pm)):
        for f in np.linspace(0, 1, max(2, int(np.linalg.norm(p1 - p0) / 0.03) + 1)):
            r = pl.kin.solve_ik(p0 + f * (p1 - p0), R, q_seed=q, num_restarts=8 if q is None else 2)
            if not r['success']: return a, False
            q = r['q']
            if np.min(np.minimum(q - pl.q_min, pl.q_max - q)) < 0.1: return a, False
            if pl.check_arm_config(s, q, check_self_collision=False)['collisions']: return a, False
    return a, True

if __name__ == '__main__':
    POSES = [(x, y, w) for x in (0.64, 0.70, 0.76) for y in (-0.28, -0.20, -0.12) for w in (-36, -27, 18, 27) if S.clearance(x, y, w) >= 0.15]
    H = list(itertools.product((8, 14), (-20, -5, 10, 25, 40), (-1,)))
    with Pool(8) as p:
        res = p.map(one, [(ps, th, psi, sd) for ps in POSES for th, psi, sd in H], chunksize=2)
    good = collections.defaultdict(list)
    for (ps, th, psi, sd), ok in res:
        if ok: good[ps].append((th, psi))
    for ps in POSES: print(ps, len(good[ps]), good[ps][:5])
