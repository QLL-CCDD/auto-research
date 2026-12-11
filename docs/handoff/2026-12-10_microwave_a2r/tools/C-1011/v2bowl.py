import sys, math, numpy as np
sys.path.insert(0, sys.argv[3])
exec(open(sys.argv[3] + '/v2.py').read().split('POSES = list')[0])
def served(b0, dx, dy, ds):
    piv = PIV0 + [dx, dy]
    b = piv + Rz(math.radians(-YAW0)) @ (b0 - PIV0)
    pl = planner_at(piv, math.radians(YAW0 + ds)); s = scene(*piv)
    mouth = np.array([piv[0] - 0.2355, piv[1] + 0.0615])
    for deg in (0, 12, 24, -12):
        pg, Rg = pose(b, 0.0, math.radians(deg)); pm, Rm = pose(mouth, 0.0816, 0.0)
        way = [(pg + [0, 0, 0.105], Rg, False), (pg, Rg, False), (pg + [0, 0, 0.045], Rg, False)]
        for f in (0.33, 0.66, 1.0):
            way.append((pg + [0, 0, 0.045] + f * (pm - pg - [0, 0, 0.045]), Rm if f > 0.5 else Rg, True))
        m, _ = run(pl, s, way)
        if m is not None: return True
    return False
xs = np.arange(0.18, 0.46, 0.045); ys = np.arange(-0.72, -0.20, 0.06)
print('cols x', [round(float(v), 3) for v in xs], '(count of 3 scene poses served)')
for y in ys[::-1]:
    print(f'{y:6.2f}', ' '.join(str(sum(served(np.array([x, y]), *c) for c in ((0, 0, 0), (-0.05, -0.03, -9), (0.05, 0.03, 9)))) for x in xs), flush=True)
