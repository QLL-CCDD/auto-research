import sys, math, itertools, collections
sys.path.insert(0, sys.argv[3])
from feas import *
for px, py in itertools.product((0.50, 0.55, 0.60), (-0.25, -0.17, -0.09)):
    s = scene(px, py); ok = []
    for side, th, phi, psi in itertools.product((1, -1), (5, 12, 20), (-35, -18, 0, 18, 35), (-10, 8, 26)):
        m, why = chain(px, py, math.radians(th), math.radians(psi), -1, s, side, math.radians(phi))
        if m is not None: ok.append((round(m, 2), side, th, phi, psi))
    ok.sort(reverse=True)
    print(px, py, len(ok), ok[:4], flush=True)
