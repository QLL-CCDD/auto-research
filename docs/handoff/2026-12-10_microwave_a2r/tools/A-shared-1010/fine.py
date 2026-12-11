import math, itertools, numpy as np
from c2 import dist, worst
for name, xr, yr, dr in (("b", (0.56,0.72), (-0.34,-0.20), (-36,-18)),):
    w = worst(xr, yr, dr, n=7, degs=np.arange(0,100.5,1.0))
    print(name, "min over box: L %.3f at %s ; R %.3f at %s" % (w["L"][0], w["L"][1], w["R"][0], w["R"][1]))
    degs = np.arange(0,100.5,1.0)
    cs = []
    for x, y, d in itertools.product(xr, yr, dr):
        yaw = math.radians(-90+d)
        cs.append((x, y, d, round(float(dist(x,y,yaw,"L",degs)),3), round(float(dist(x,y,yaw,"R",degs)),3)))
    print(" corners (x,y,dyaw,L,R):", cs)
    print(" door@100 only, corners L min", round(min(float(dist(x,y,math.radians(-90+d),"L",[100])) for x,y,d in itertools.product(xr,yr,dr)),3))
