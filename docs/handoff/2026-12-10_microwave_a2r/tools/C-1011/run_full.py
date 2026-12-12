"""Full pick -> lift -> mouth -> in -> place -> out chain for random oven / bowl placements; finger vs bowl wall check."""
import sys, math, collections
sys.path.insert(0, sys.argv[3])
from feas import *
TH, PHI, PSI, SIDE, Z = math.radians(12), math.radians(18), math.radians(10), -1, 0.049
R_P = 0.0605

def grasp_rot():
    R, h, lat = rot_side(TH, PSI, -1)
    a, x = R[:, 2], R[:, 0]
    x = x * math.cos(PHI) + np.cross(a, x) * math.sin(PHI)
    return np.stack([x, np.cross(a, x), a], axis=1), lat
R, LAT = grasp_rot()

def line(pl, s, pts, q, check=True):
    marg = 9.0
    for p0, p1 in zip(pts[:-1], pts[1:]):
        n = max(2, int(np.linalg.norm(p1 - p0) / 0.025) + 1)
        for t in np.linspace(0, 1, n):
            r = pl.kin.solve_ik(p0 + (p1 - p0) * t, R_now[0], q_seed=q, num_restarts=12 if q is None else 2)
            if not r['success']:
                return None, q, 'ik'
            q = np.asarray(r['q'])
            d = pl.check_arm_config(s, q, check_self_collision=False)
            if check and d['collisions']:
                return None, q, d['collisions'][0]['obstacle']
            marg = min(marg, float(np.min(np.minimum(q - pl.q_min, pl.q_max - q))))
    return marg, q, 'ok'
R_now = [R]

def run(bowl, dx, dy, yw):
    px, py = 0.62 + dx, -0.14 + dy
    s = scene(px, py); yaw = math.radians(yw); pivot = np.array([px, py])
    pl = planner_at(pivot, yaw)
    b = bowl + np.array([dx, dy])   # scene_se2 moves bowl with the oven: fixed relative pose in the oven-aligned frame
    # bowl is a body of revolution: pick with the world heading PSI (aligned frame heading PSI - yaw)
    def pose(c, zb, psi):
        h = np.array([math.cos(psi), math.sin(psi), 0.0]); lat = np.array([-h[1], h[0], 0.0])
        a = math.cos(TH) * h - np.array([0, 0, math.sin(TH)])
        x = -lat
        x = x * math.cos(PHI) + np.cross(a, x) * math.sin(PHI)
        return np.array([c[0], c[1], zb + Z]) + SIDE * R_P * lat, np.stack([x, np.cross(a, x), a], axis=1)
    p_pick, Rp = pose(b, 0.0, PSI)
    R_now[0] = Rp
    m1, q, why = line(pl, s, [p_pick + [0, 0, 0.07], p_pick, p_pick + [0, 0, 0.09]], None)
    if m1 is None: return None, 'pick:' + why
    tt = np.array([px + 0.0095, py + 0.0615])
    p_place, Ri = pose(tt - [0.01, 0], 0.0636, PSI)
    high = p_place + [0, 0, 0.015]
    mouth = high - [tt[0] - 0.01 - (px - 0.1505 - 0.085), 0, 0]
    # transport: rotate heading from PSI - yaw to PSI along the way (checked at the ends and the middle)
    start = p_pick + np.array([0, 0, 0.09])
    for t in np.linspace(0.2, 1.0, 5):
        _, Rt = pose(b, 0.0, PSI)
        R_now[0] = Rt
        p = start + (mouth - start) * t
        m2, q, why = line(pl, s, [p, p], q)
        if m2 is None: return None, 'transport:' + why
    R_now[0] = Ri
    m3, q, why = line(pl, s, [mouth, high, p_place, high, mouth], q)
    if m3 is None: return None, 'insert:' + why
    return min(m1, m3), 'ok'

rng = np.random.default_rng(0)
stats = collections.defaultdict(lambda: [0, 0]); why_c = collections.Counter(); margins = []
for i in range(160):
    bowl = np.array([rng.uniform(0.22, 0.35), rng.uniform(-0.56, -0.34)])
    m, why = run(bowl, rng.uniform(-0.05, 0.05), rng.uniform(-0.03, 0.03), rng.uniform(-12, 12))
    key = (int((bowl[0] - 0.18) // 0.033), int((bowl[1] + 0.56) // 0.055))
    stats[key][0] += m is not None; stats[key][1] += 1; why_c[why] += 1
    if m is not None: margins.append(m)
    if i % 40 == 39:
        print(i + 1, dict(why_c), 'margin p5', round(float(np.percentile(margins or [0], 5)), 2), flush=True)
for k in sorted(stats): print('x', round(0.22 + k[0] * 0.033, 3), 'y', round(-0.56 + k[1] * 0.055, 2), stats[k])
