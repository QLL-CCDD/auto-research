"""Feasibility at the group's shared oven placement (x 0.62, y -0.14, yaw -90 deg) and its scene_se2 corners."""
import sys, math, itertools
sys.path.insert(0, sys.argv[3])
from feas import *
POSES = [(0.0, 0.0, 0)] + [(dx, dy, yw) for dx in (-0.05, 0.05) for dy in (-0.03, 0.03) for yw in (-12, 12)]
COMBOS = list(itertools.product((1, -1), (12, 20), (-18, 15), (10, 35, 60), (0.0, 0.025)))
res = {c: [] for c in COMBOS}
for dx, dy, yw in POSES:
    px, py = 0.62 + dx, -0.14 + dy
    s = scene(px, py); pl = planner_at(np.array([px, py]), math.radians(yw))
    n = 0
    for c in COMBOS:
        side, th, phi, psi, back = c
        m, why = chain(px, py, math.radians(th), math.radians(psi), -1, s, side, math.radians(phi), back, pl)
        res[c].append(m); n += m is not None
    print('pose', dx, dy, yw, 'feasible combos', n, flush=True)
rank = sorted(res.items(), key=lambda kv: (sum(v is not None for v in kv[1]), min([v for v in kv[1] if v is not None] or [0])), reverse=True)
for c, v in rank[:8]:
    print('side th phi psi back', c, 'poses', sum(x is not None for x in v), '/', len(v), 'margins', [None if x is None else round(x, 2) for x in v])
