"""Shared placement v2: CPU kinematic + arm-vs-oven collision check of the insert chain, then bowl positions."""
import sys, math, itertools, collections
sys.path.insert(0, sys.argv[3])
from feas import *
PIV0 = np.array([0.69, -0.17]); YAW0 = -3.0
TH, PSI, PHI = math.radians(12), math.radians(10), math.radians(18)
def Rz(d):
    c, s = math.cos(d), math.sin(d); return np.array([[c, -s], [s, c]])
def pose(c, z, d):
    h = np.array([math.cos(PSI + d), math.sin(PSI + d), 0.0]); lat = np.array([-h[1], h[0], 0.0])
    a = math.cos(TH) * h - np.array([0, 0, math.sin(TH)]); x = -lat
    x = x * math.cos(PHI) + np.cross(a, x) * math.sin(PHI)
    return np.array([c[0], c[1], z + 0.049]) - 0.0605 * lat, np.stack([x, np.cross(a, x), a], axis=1)
def run(pl, s, way):
    q, marg = None, 9.0
    for p, R, chk in way:
        r = pl.kin.solve_ik(p, R, q_seed=q, num_restarts=10 if q is None else 3)
        if not r['success']: return None, 'ik'
        q = r['q']; marg = min(marg, float(np.min(np.minimum(q - pl.q_min, pl.q_max - q))))
        if chk:
            c = pl.check_arm_config(s, q, check_self_collision=False)['collisions']
            if c: return None, c[0]['obstacle']
    return marg, 'ok'
POSES = list(itertools.product((-0.05, 0.0, 0.05), (-0.03, 0.03), (-9.0, 0.0, 9.0)))
bad = collections.Counter(); margs = []
for dx, dy, ds in POSES:
    px, py = PIV0 + [dx, dy]
    pl = planner_at(np.array([px, py]), math.radians(YAW0 + ds)); s = scene(px, py)
    tt = np.array([px - 0.0005 + 0.0, py + 0.0615])
    mouth = np.array([px - 0.2355, py + 0.0615])
    way = []
    pm, R = pose(mouth, 0.0816, 0.0); ph, _ = pose(tt, 0.0816, 0.0); pp, _ = pose(tt, 0.0636, 0.0)
    for a, b in ((pm, ph), (ph, pp), (pp, ph), (ph, pm)):
        for f in np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.025) + 1)):
            way.append((a + f * (b - a), R, True))
    m, why = run(pl, s, way)
    if m is None: bad[(dx, dy, ds, why)] += 1
    else: margs.append(m)
print('insert chain ok', len(margs), '/', len(POSES), 'min margin', round(min(margs or [0]), 2), 'fail', list(bad)[:8], flush=True)
