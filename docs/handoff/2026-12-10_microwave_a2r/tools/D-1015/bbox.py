from pxr import Usd, UsdGeom, UsdPhysics
import sys
def show(path, names):
    st = Usd.Stage.Open(path)
    cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
    for p in st.Traverse():
        if (not names and p == st.GetDefaultPrim()) or p.GetName() in names:
            r = cache.ComputeWorldBound(p).ComputeAlignedRange()
            print(p.GetPath(), [round(v, 4) for v in r.GetMin()], [round(v, 4) for v in r.GetMax()])
        if p.HasAPI(UsdPhysics.MassAPI) and not names:
            print(" mass", p.GetPath(), UsdPhysics.MassAPI(p).GetMassAttr().Get())
show(sys.argv[1], [])
show(sys.argv[2], ["Turntable", "disc", "rim_000", "coupler"])
