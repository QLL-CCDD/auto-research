"""#1011 widening, CPU only: which oven poses admit the insert chain (door at 90 deg) and satisfy C2."""
import sys, math, itertools, json
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, sys.argv[3])
from feas import mp, planner_at, scene, BASE

TH, PSI, PHI = math.radians(12), math.radians(10), math.radians(18)
def pose(c, z, d=0.0):
    h = np.array([math.cos(PSI + d), math.sin(PSI + d), 0.0]); lat = np.array([-h[1], h[0], 0.0])
    a = math.cos(TH) * h - np.array([0, 0, math.sin(TH)]); x = -lat
    x = x * math.cos(PHI) + np.cross(a, x) * math.sin(PHI)
    return np.array([c[0], c[1], z + 0.049]) - 0.0605 * lat, np.stack([x, np.cross(a, x), a], axis=1)

# oven body and the door at 90 deg, as local rectangles (body frame x right, y depth)
RECTS = ((-0.24, 0.24, -0.18, 0.18), (-0.25, -0.222, -0.53, -0.15))
def clearance(px, py, yaw_deg):
    a = math.radians(-90 + yaw_deg); c, s = math.cos(a), math.sin(a)
    best = 9.0
    for x0, x1, y0, y1 in RECTS:
        for bx, by in ((0.0, 0.28), (0.0, -0.28)):
            lx, ly = c * (bx - px) + s * (by - py), -s * (bx - px) + c * (by - py)
            best = min(best, math.hypot(max(x0 - lx, 0, lx - x1), max(y0 - ly, 0, ly - y1)))
    return best

def insert(args):
    px, py, yaw = args
    clr = clearance(px, py, yaw)
    if clr < 0.15:
        return (px, py, yaw, round(clr, 3), None, 'c2')
    pl = planner_at(np.array([px, py]), math.radians(yaw)); s = scene(px, py)
    tt = np.array([px - 0.0005, py + 0.0615]); mouth = np.array([px - 0.2355, py + 0.0615])
    pm, R = pose(mouth, 0.0816); ph, _ = pose(tt, 0.0816); pp, _ = pose(tt, 0.0636)
    q, marg = None, 9.0
    for a, b in ((pm, ph), (ph, pp), (pp, ph), (ph, pm)):
        for f in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.03) + 1)):
            r = pl.kin.solve_ik(a + f * (b - a), R, q_seed=q, num_restarts=8 if q is None else 2)
            if not r['success']:
                return (px, py, yaw, round(clr, 3), None, 'ik')
            q = r['q']; marg = min(marg, float(np.min(np.minimum(q - pl.q_min, pl.q_max - q))))
            col = pl.check_arm_config(s, q, check_self_collision=False)['collisions']
            if col:
                return (px, py, yaw, round(clr, 3), None, col[0]['obstacle'])
    return (px, py, yaw, round(clr, 3), round(marg, 2), 'ok')

if __name__ == '__main__':
    X = [round(v, 3) for v in np.arange(0.54, 0.801, 0.04)]
    Y = [round(v, 3) for v in np.arange(-0.38, 0.061, 0.04)]
    W = list(range(-45, 46, 9))
    with Pool(8) as p:
        res = p.map(insert, list(itertools.product(X, Y, W)), chunksize=4)
    json.dump(res, open(sys.argv[4], 'w'))
    ok = {(r[0], r[1], r[2]) for r in res if r[5] == 'ok' and r[4] >= 0.1}
    from collections import Counter
    print('poses', len(res), 'ok', len(ok), Counter(r[5] for r in res).most_common(8))
    # largest axis-aligned box in (x, y, yaw) whose grid points are all ok
    best = []
    for i0, i1 in itertools.combinations(range(len(X)), 2):
        for j0, j1 in itertools.combinations(range(len(Y)), 2):
            for k0, k1 in itertools.combinations(range(len(W)), 2):
                tot = fine = 0
                for x in X[i0:i1 + 1]:
                    for y in Y[j0:j1 + 1]:
                        for w in W[k0:k1 + 1]:
                            tot += 1; fine += (x, y, w) in ok
                frac = fine / tot
                if frac >= 0.9:
                    vol = (X[i1] - X[i0]) * (Y[j1] - Y[j0]) * (W[k1] - W[k0])
                    best.append((vol, frac, X[i0], X[i1], Y[j0], Y[j1], W[k0], W[k1]))
    best.sort(reverse=True)
    print('top boxes (vol, ok_frac, x0, x1, y0, y1, yaw0, yaw1) with >=90% grid ok:')
    for b in best[:6]: print([round(v, 3) for v in b])
    print('with yaw span >= 45:', [[round(v, 3) for v in b] for b in best if b[7] - b[6] >= 45][:5])
