"""CPU kinematic map of bowl positions (nominal frame) the expert's chain can serve; no simulation."""
import sys, math
sys.path.insert(0, sys.argv[3])
from feas import *
TH, PSI, PHI = math.radians(12), math.radians(10), math.radians(18)
def pose(c, z, d):
    h = np.array([math.cos(PSI + d), math.sin(PSI + d), 0.0]); lat = np.array([-h[1], h[0], 0.0])
    a = math.cos(TH) * h - np.array([0, 0, math.sin(TH)]); x = -lat
    x = x * math.cos(PHI) + np.cross(a, x) * math.sin(PHI)
    return np.array([c[0], c[1], z + 0.049]) - 0.0605 * lat, np.stack([x, np.cross(a, x), a], axis=1)
def served(bowl, dx, dy, yw):
    px, py = 0.62 + dx, -0.14 + dy
    pl = planner_at(np.array([px, py]), math.radians(yw)); s = scene(px, py)
    b = bowl + np.array([dx, dy])
    mouth = np.array([px - 0.2355 + 0.0, py + 0.0615])
    for deg in (0, 12, 24, -12):
        d = math.radians(deg)
        pg, Rg = pose(b, 0.0, d); pm, Rm = pose(mouth, 0.0816, 0.0)
        way = [(pg + [0, 0, 0.13], Rg, False), (pg, Rg, False), (pg + [0, 0, 0.045], Rg, False)]
        for f in (0.33, 0.66, 1.0):
            way.append((pg + [0, 0, 0.045] + f * (pm - pg - [0, 0, 0.045]), Rm if f > 0.5 else Rg, True))
        q, ok = None, True
        for p, R, chk in way:
            r = pl.kin.solve_ik(p, R, q_seed=q, num_restarts=6 if q is None else 3)
            if not r['success'] or np.min(np.minimum(r['q'] - pl.q_min, pl.q_max - r['q'])) < 0.1:
                ok = False; break
            q = r['q']
            if chk and pl.check_arm_config(s, q, check_self_collision=False)['collisions']:
                ok = False; break
        if ok: return True
    return False
xs = np.arange(0.08, 0.50, 0.05); ys = np.arange(-0.82, -0.18, 0.05)
print('rows y (top = near oven centre), cols x', [round(float(v), 2) for v in xs])
for y in ys[::-1]:
    row = ''
    for x in xs:
        if (x > 0.38 and y > -0.50) or math.hypot(x, y + 0.28) < 0.20:
            row += '  . '; continue
        n = sum(served(np.array([x, y]), *c) for c in ((0, 0, 0), (-0.05, -0.03, -12), (0.05, 0.03, 12)))
        row += f'  {n} '
    print(f'{y:6.2f}', row, flush=True)
