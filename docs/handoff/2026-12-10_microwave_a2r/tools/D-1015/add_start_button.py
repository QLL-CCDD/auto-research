"""One-off pxr script (#1015): add the movable START key to the shared microwave USD.

    python add_start_button.py <shared object.usda> <out object.usda>

The shared file is not modified: the output is a layer next to a copy of the shared batch directory's files.
"""
import shutil
import sys
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

CENTRE = Gf.Vec3d(0.2027, -0.184, 0.1528)       # key face centre, body frame
W, D, H = 0.0277, 0.007, 0.0123
TRAVEL, STIFFNESS, DAMPING, MASS = 0.003, 800.0, 6.0, 0.008
# texture pixel box of the START key in keypad-panel.png (1536 px square)
PX = (779, 1272, 1142, 1433)


def find(stage, name, type_name=None):
    hits = [p for p in stage.Traverse() if p.GetName() == name and (type_name is None or p.GetTypeName() == type_name)]
    if len(hits) != 1:
        raise SystemExit(f"{name}: {len(hits)} prims match ({[str(p.GetPath()) for p in hits]})")
    return hits[0]


def main(src: Path, out: Path):
    if out.parent.exists():
        raise SystemExit(f"{out.parent} exists")
    shutil.copytree(src.parent, out.parent)
    if src.name != out.name:
        (out.parent / src.name).rename(out)
    stage = Usd.Stage.Open(str(out))
    release = find(stage, "Release_button", "Xform")
    release_joint = UsdPhysics.PrismaticJoint(find(stage, "release", "PhysicsPrismaticJoint"))
    body = release.GetParent()
    link = UsdGeom.Xform.Define(stage, body.GetPath().AppendChild("StartButton"))
    prim = link.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(MASS)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, D / 2, 0.0))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*[MASS / 12 * v for v in (D * D + H * H, W * W + H * H, W * W + D * D)]))
    # place it the way the release key is placed: its pose relative to the body, moved by the difference of centres
    body_world = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(0)
    world = Gf.Matrix4d(1.0).SetTranslate(CENTRE) * body_world
    reset = UsdGeom.Xformable(release).GetResetXformStack()
    link.AddTransformOp().Set(world if reset else world * body_world.GetInverse())
    link.SetResetXformStack(reset)

    half = Gf.Vec3f(W / 2, D / 2, H / 2)
    cube = UsdGeom.Cube.Define(stage, prim.GetPath().AppendPath("Colliders/cap"))
    UsdGeom.Xform.Define(stage, prim.GetPath().AppendChild("Colliders"))
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(0.0, D / 2, 0.0))
    cube.AddScaleOp().Set(Gf.Vec3f(W, D, H))
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    src_cap = find_under(release, "cap", "Cube")
    mat = UsdShade.MaterialBindingAPI(src_cap).GetDirectBinding("physics").GetMaterial()
    if mat:
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat, materialPurpose="physics")

    # visual box: front face carries the START print, the other faces sample a plain green patch
    x, y0, y1, z = half[0], 0.0, D, half[2]
    pts = [(-x, y0, -z), (x, y0, -z), (x, y0, z), (-x, y0, z), (-x, y1, -z), (x, y1, -z), (x, y1, z), (-x, y1, z)]
    faces = [(0, 1, 2, 3), (1, 5, 6, 2), (5, 4, 7, 6), (4, 0, 3, 7), (3, 2, 6, 7), (4, 5, 1, 0)]
    u0, u1, v0, v1 = PX[0] / 1536, PX[2] / 1536, 1 - PX[3] / 1536, 1 - PX[1] / 1536
    green = (u0 + 0.01, v0 + 0.01)
    st = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)] + [green] * 20
    mesh = UsdGeom.Mesh.Define(stage, prim.GetPath().AppendChild("Cap"))
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr([Gf.Vec3f(-x, 0, -z), Gf.Vec3f(x, D, z)])
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
        Vt.Vec2fArray([Gf.Vec2f(*c) for c in st]))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(make_material(stage, out.parent))

    jpath = release_joint.GetPath().GetParentPath().AppendChild("start_press")
    joint = UsdPhysics.PrismaticJoint.Define(stage, jpath)
    joint.CreateBody0Rel().SetTargets(release_joint.GetBody0Rel().GetTargets())
    joint.CreateBody1Rel().SetTargets([prim.GetPath()])
    lp0 = release_joint.GetLocalPos0Attr().Get()
    rel_t = UsdGeom.Xformable(release).ComputeLocalToWorldTransform(0) * body_world.GetInverse()
    shift = Gf.Vec3f(CENTRE - rel_t.ExtractTranslation())
    joint.CreateLocalPos0Attr(lp0 + shift)
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
    joint.CreateLocalRot0Attr(release_joint.GetLocalRot0Attr().Get())
    joint.CreateLocalRot1Attr(release_joint.GetLocalRot1Attr().Get())
    joint.CreateAxisAttr(release_joint.GetAxisAttr().Get())
    joint.CreateLowerLimitAttr(0.0)
    joint.CreateUpperLimitAttr(TRAVEL)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(STIFFNESS)
    drive.CreateDampingAttr(DAMPING)
    drive.CreateTargetPositionAttr(0.0)
    joint.GetPrim().AddAppliedSchema("PhysicsJointStateAPI:linear")
    stage.GetRootLayer().Save()
    print("wrote", out, "link", prim.GetPath(), "joint", jpath, "release_translation", rel_t.ExtractTranslation())


def find_under(root, name, type_name):
    hits = [p for p in Usd.PrimRange(root) if p.GetName() == name and p.GetTypeName() == type_name]
    if len(hits) != 1:
        raise SystemExit(f"{name} under {root.GetPath()}: {len(hits)} prims")
    return hits[0]


def make_material(stage, batch_dir: Path):
    textures = sorted(batch_dir.rglob("keypad-panel.png"))
    if len(textures) != 1:
        raise SystemExit(f"keypad-panel.png: {textures}")
    rel = "./" + str(textures[0].relative_to(batch_dir))
    root = stage.GetDefaultPrim().GetPath()
    mat = UsdShade.Material.Define(stage, root.AppendPath("Materials/StartKey"))
    reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("St"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    tex = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Albedo"))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(rel)
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    surf = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Surface"))
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return mat


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
