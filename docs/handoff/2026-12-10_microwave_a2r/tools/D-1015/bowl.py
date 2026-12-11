from pxr import Usd, UsdGeom, UsdPhysics
import sys, math
st = Usd.Stage.Open(sys.argv[1])
cache = UsdGeom.XformCache(0)
for p in st.Traverse():
    if p.IsA(UsdGeom.Mesh):
        M = cache.GetLocalToWorldTransform(p)
        pts = [M.Transform(v) for v in UsdGeom.Mesh(p).GetPointsAttr().Get()]
        r = [math.hypot(v[0], v[1]) for v in pts]; z = [v[2] for v in pts]
        low = [rr for rr, zz in zip(r, z) if zz < min(z) + 0.003]
        print(p.GetPath(), "col" if p.HasAPI(UsdPhysics.CollisionAPI) else "vis", "rmax", round(max(r), 4), "z", round(min(z), 4), round(max(z), 4), "base_r", round(max(low), 4))
