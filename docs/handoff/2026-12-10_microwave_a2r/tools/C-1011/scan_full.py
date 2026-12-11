"""Widened #1011 layout, CPU only: random oven box x bowl samples (with the spec's rejection rules), full chain."""
import sys, math, json, collections
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, sys.argv[3]); sys.path.insert(0, '.')
from feas import mp, planner_at, scene, BASE
from scan_oven import clearance

TH, PSI, PHI, R, Z = math.radians(8), math.radians(10), math.radians(18), 0.061, 0.051
OX, OY, OW = (0.64, 0.77), (-0.26, -0.10), (-36.0, 12.0)
BX, BY = (0.20, 0.46), (-0.75, -0.18)
HEAD = (0, 12, -12, 24, 36, -24)
VIA = float(__import__('os').environ.get('VIA', '0.06'))

def tcp(c, z, head):                       # head: world heading of the approach (rad)
    h = np.array([math.cos(head), math.sin(head), 0.0]); lat = np.array([-h[1], h[0], 0.0])
    a = math.cos(TH) * h - np.array([0, 0, math.sin(TH)]); x = -lat
    x = x * math.cos(PHI) + np.cross(a, x) * math.sin(PHI)
    return np.array([c[0], c[1], z + Z]) - R * lat, np.stack([x, np.cross(a, x), a], axis=1)

def draw(rng):
    ov = (rng.uniform(*OX), rng.uniform(*OY), rng.uniform(*OW))
    for _ in range(64):
        b = np.array([rng.uniform(*BX), rng.uniform(*BY)])
        d = min(math.hypot(b[0], b[1] - 0.28), math.hypot(b[0], b[1] + 0.28)) - 0.065
        if math.hypot(b[0] - ov[0], b[1] - ov[1]) >= 0.36 and d >= 0.15:
            return ov, b
    return ov, None

def run(seed):
    rng = np.random.default_rng(seed)
    (px, py, yw), b = draw(rng)
    if b is None: return (seed, px, py, yw, None, None, 'reject')
    piv = np.array([px, py]); d = math.radians(yw)
    c, s_ = math.cos(-d), math.sin(-d); Rm = np.array([[c, -s_], [s_, c]])   # world -> oven-aligned frame
    bl = piv + Rm @ (b - piv)
    pl = planner_at(piv, d); s = scene(px, py)
    tt = np.array([px - 0.0005, py + 0.0615]); mouth = np.array([px - 0.2355, py + 0.0615])
    pm, Ri = tcp(mouth, 0.0816, PSI); ph, _ = tcp(tt, 0.0816, PSI); pp, _ = tcp(tt, 0.0636, PSI)
    why = 'none'
    for deg in HEAD:
        head = PSI + math.radians(deg) - d          # aligned-frame heading of a world-chosen pick heading
        pg, Rg = tcp(bl, 0.001, head)
        way = [(pg + [0, 0, 0.105], Rg, False), (pg, Rg, False), (pg + [0, 0, 0.045], Rg, False)]
        start = pg + [0, 0, 0.045]
        via = pm - np.array([VIA, 0, 0])
        for f in (0.33, 0.66, 1.0):
            _, Rt = tcp(mouth, 0.0816, head + f * (PSI - head))
            way.append((start + f * (via - start), Rt, True))
        way.append(((via + pm) / 2, Ri, True))
        way.append((pm, Ri, True))
        for a0, a1 in ((pm, ph), (ph, pp), (pp, ph), (ph, pm)):
            for f in np.linspace(0, 1, max(2, int(np.linalg.norm(a1 - a0) / 0.04) + 1)):
                way.append((a0 + f * (a1 - a0), Ri, True))
        q = None; ok = True
        for i, (p, Rw, chk) in enumerate(way):
            r = pl.kin.solve_ik(p, Rw, q_seed=q, num_restarts=6 if q is None else 2)
            if not r['success'] or np.min(np.minimum(r['q'] - pl.q_min, pl.q_max - r['q'])) < 0.08:
                ok, why = False, ('pick-ik' if i < 3 else 'carry-ik' if i < 8 else 'insert-ik'); break
            q = r['q']
            if chk and pl.check_arm_config(s, q, check_self_collision=False)['collisions']:
                ok, why = False, ('carry-col' if i < 8 else 'insert-col'); break
        if ok: return (seed, px, py, yw, float(b[0]), float(b[1]), 'ok:%d' % deg)
    return (seed, px, py, yw, float(b[0]), float(b[1]), why)

if __name__ == '__main__':
    with Pool(8) as p:
        res = p.map(run, range(int(sys.argv[4])), chunksize=2)
    json.dump(res, open('full.json', 'w'))
    c = collections.Counter(r[6].split(':')[0] for r in res); print(dict(c))
    print('C2 oven min over samples', round(min(clearance(r[1], r[2], r[3]) for r in res), 3))
    def tab(i, edges, name):
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = [r for r in res if r[i] is not None and lo <= r[i] < hi]
            if s: print(name, round(lo, 2), round(hi, 2), round(sum(r[6].startswith('ok') for r in s) / len(s), 2), len(s))
    tab(1, np.linspace(*OX, 4), 'oven_x'); tab(2, np.linspace(*OY, 4), 'oven_y'); tab(3, np.linspace(*OW, 5), 'oven_yaw')
    tab(4, np.linspace(*BX, 5), 'bowl_x'); tab(5, np.linspace(*BY, 6), 'bowl_y')
