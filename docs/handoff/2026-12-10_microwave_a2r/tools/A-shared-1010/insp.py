import sys,re,collections
from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Gf
s=Usd.Stage.Open(sys.argv[1])
print(s.GetDefaultPrim().GetPath(), UsdGeom.GetStageMetersPerUnit(s), UsdGeom.GetStageUpAxis(s))
xc=UsdGeom.XformCache(); bc=UsdGeom.BBoxCache(Usd.TimeCode.Default(),["default","render","proxy","guide"])
def bb(p):
    r=bc.ComputeWorldBound(p).ComputeAlignedRange()
    return None if r.IsEmpty() else ([round(v,4) for v in r.GetMin()],[round(v,4) for v in r.GetMax()])
def walk(p,d=0):
    ind="  "*d
    if p.GetName()=="Colliders":
        kids=p.GetChildren()
        c=collections.Counter(re.sub(r"_?[0-9]+$","",k.GetName()) for k in kids)
        print(ind+f"Colliders x{len(kids)}")
        g={}
        for k in kids:
            n=re.sub(r"_?[0-9]+$","",k.GetName()); b=bb(k)
            if not b: continue
            lo,hi=g.get(n,([9]*3,[-9]*3))
            g[n]=([min(a,x) for a,x in zip(lo,b[0])],[max(a,x) for a,x in zip(hi,b[1])])
        for n,b in g.items():
            m,_=UsdShade.MaterialBindingAPI(next(k for k in kids if k.GetName().startswith(n))).ComputeBoundMaterial("physics")
            k0=next(k for k in kids if k.GetName().startswith(n))
            ap=k0.GetAttribute("physics:approximation")
            print(ind+f"   {n} x{c[n]} bb={b} {k0.GetTypeName()} {ap.Get() if ap else ''} mat={m.GetPath().name if m else None}")
        return
    extra=""
    if p.HasAPI(UsdPhysics.MassAPI):
        m=UsdPhysics.MassAPI(p); extra+=f" mass={m.GetMassAttr().Get()} com={m.GetCenterOfMassAttr().Get()} I={m.GetDiagonalInertiaAttr().Get()}"
    if p.IsA(UsdGeom.Xformable) and d<6:
        t=xc.GetLocalToWorldTransform(p).ExtractTranslation()
        extra+=f" t={[round(v,4) for v in t]} bb={bb(p)} reset={UsdGeom.Xformable(p).GetResetXformStack()}"
    if p.IsA(UsdPhysics.Joint) or p.GetTypeName()=="PhysicsScene":
        for a in p.GetAttributes():
            if a.HasAuthoredValue(): extra+=f"\n{ind}    {a.GetName()}={a.Get()}"
        for rel in p.GetRelationships(): extra+=f"\n{ind}    {rel.GetName()}->{rel.GetTargets()}"
    ap=p.GetAppliedSchemas()
    print(ind+p.GetName()+" ["+p.GetTypeName()+"] "+(str(ap) if ap else "")+extra)
    if p.IsA(UsdPhysics.MaterialAPI if False else UsdShade.Material):
        for a in p.GetAttributes():
            if a.GetName().startswith("physics") and a.HasAuthoredValue(): print(ind+"    ",a.GetName(),a.Get())
    if d<7 and not p.IsA(UsdShade.Material):
        for k in p.GetChildren(): walk(k,d+1)
walk(s.GetDefaultPrim())
