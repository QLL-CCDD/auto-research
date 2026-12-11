"""Bake the shared microwave asset (batch ``bimanual-microwave-r1``) from ForgeCAD SimReady ``microwave_oven``.

Source: HF dataset ForgeCAD/simready-assets @ b94ea770666b6c0f82e09a78e9fcb375b223e3b1, ``microwave_oven/`` (CC-BY-4.0).
Visual geometry, collider geometry, masses, inertias, joint frames / limits and the turntable mimic are kept 1:1.
Changes:
- composed and flattened; PhysicsScene, animation time samples and the ``grasp_identifier`` guide curves removed;
- Door / Turntable / Roller_ring / Release_button keep ``!resetXformStack!`` with one plain ``xformOp:transform``;
- articulation self-collisions off on the root (``physxArticulation:enabledSelfCollisions = false``);
- SimReady physics materials replaced by the frictions in FRICTION below (feet get rubber);
- source drive damping of the ``door`` joint zeroed (the task spec sets the hinge damping and friction);
- texture / MDL references made relative;
- keypad membrane (visual only): the source ``st`` is skewed 5.6 deg and the ``UsdTransform2d`` offset puts the START
  key half off the panel and the display in the lower half; ``st`` is rewritten as an orthographic front projection of
  the 117 mm square texture and the transform node set to identity (see ``keypad_uv``).

Run with any pxr Python:  python build_microwave_assets.py --src <snapshot>/microwave_oven --out <new dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

BATCH = "bimanual-microwave-r1"
REVISION = "b94ea770666b6c0f82e09a78e9fcb375b223e3b1"
NAME = "microwave.oven.forgecad_microwave_oven.std"
ROOT = "/Model/Geometry/Body"
NESTED = ("Door", "Turntable", "Roller_ring", "Release_button")
# (static, dynamic, restitution)
FRICTION = {
    "painted_steel": (0.45, 0.35, 0.0),   # powder-coated / enamelled steel shell and cavity, against pads and ceramics
    "abs_plastic": (0.50, 0.40, 0.0),     # release button
    "glass_door": (0.50, 0.40, 0.0),      # tempered glass front and ABS door frame against rubber pads
    "tray_glass": (0.40, 0.30, 0.0),      # borosilicate / soda-lime turntable against glazed ceramic
    "rubber_foot": (0.90, 0.80, 0.0),     # rubber feet on a laminate / wood worktop
}
BIND = {"painted_steel_and_abs": "painted_steel", "steel_copper_and_ferrite": "painted_steel", "abs": "abs_plastic",
        "glass_and_steel_door": "glass_door", "soda_lime_glass_tray": "tray_glass"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def strip_time_samples(layer: Sdf.Layer) -> list[str]:
    done = []

    def visit(path):
        if path.IsPropertyPath():
            spec = layer.GetAttributeAtPath(path)
            if spec is not None and spec.HasInfo("timeSamples"):
                spec.ClearInfo("timeSamples")
                done.append(str(path))

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return done


def materials(stage):
    scope = "/Model/PhysicsMaterials"
    stage.DefinePrim(scope, "Scope")
    mats = {}
    for name, (fs, fd, e) in FRICTION.items():
        m = UsdShade.Material.Define(stage, f"{scope}/{name}")
        api = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
        api.CreateStaticFrictionAttr(fs)
        api.CreateDynamicFrictionAttr(fd)
        api.CreateRestitutionAttr(e)
        mats[name] = m
    rebound = {}
    for p in list(stage.Traverse()):
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        old, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")
        name = "rubber_foot" if p.GetName().startswith("feet") else BIND[old.GetPath().name]
        api = UsdShade.MaterialBindingAPI.Apply(p)
        api.Bind(mats[name], UsdShade.Tokens.weakerThanDescendants, "physics")
        rebound[name] = rebound.get(name, 0) + 1
    return rebound


def textures(stage, src: Path, vdir: Path):
    done = []
    for p in stage.TraverseAll():
        for a in p.GetAttributes():
            if a.GetTypeName() == Sdf.ValueTypeNames.Asset and a.Get() and a.Get().path:
                name = Path(a.Get().path).name
                found = next((src / "simready_usd").rglob(name), None)
                if found is None:
                    continue  # renderer built-in MDL
                (vdir / "textures").mkdir(exist_ok=True)
                shutil.copyfile(found, vdir / "textures" / name)
                a.Set(Sdf.AssetPath(f"./textures/{name}"))
                done.append(name)
    return sorted(set(done))


KEYPAD_CENTRE = (0.188, 0.1973)   # panel centre (x, z) in the root frame
KEYPAD_SCALE = 8.547              # 1 / 0.117 m: the square texture spans the 117 mm panel height


def keypad_uv(stage) -> dict:
    """u = 0.5 + (x - 0.188) * 8.547, v = 0.5 + (z - 0.1973) * 8.547: display centre at (x 0.188, z 0.2393), START
    key at (x 0.2027, z 0.1528), 27.7 x 12.3 mm, STOP key at x 0.1733."""
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"{ROOT}/Keypad/Membrane/Membrane_mesh"))
    to_root = UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
    uv = []
    for v in mesh.GetPointsAttr().Get():
        w = to_root.Transform(Gf.Vec3d(*map(float, v)))
        uv.append(Gf.Vec2f(0.5 + (w[0] - KEYPAD_CENTRE[0]) * KEYPAD_SCALE, 0.5 + (w[2] - KEYPAD_CENTRE[1]) * KEYPAD_SCALE))
    st = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("st")
    if st.IsIndexed():
        st.BlockIndices()
    st.Set(uv)
    st.SetInterpolation(UsdGeom.Tokens.vertex)
    tile = stage.GetPrimAtPath("/Model/Materials/Keypad/Tile")
    tile.GetAttribute("inputs:rotation").Set(0.0)
    tile.GetAttribute("inputs:scale").Set(Gf.Vec2f(1.0, 1.0))
    tile.GetAttribute("inputs:translation").Set(Gf.Vec2f(0.0, 0.0))
    us, vs = [p[0] for p in uv], [p[1] for p in uv]
    return {"points": len(uv), "u": [round(min(us), 3), round(max(us), 3)], "v": [round(min(vs), 3), round(max(vs), 3)]}


def bake(src: Path, vdir: Path) -> dict:
    layer = Usd.Stage.Open(str(src / "simready_usd" / "microwave_oven.usda")).Flatten()
    layer.documentation = ""
    layer.customLayerData = {}
    for k in ("startTimeCode", "endTimeCode"):
        layer.pseudoRoot.ClearInfo(k)
    samples = strip_time_samples(layer)
    stage = Usd.Stage.Open(layer)
    xc = UsdGeom.XformCache()
    inv = xc.GetLocalToWorldTransform(stage.GetPrimAtPath(ROOT)).GetInverse()
    local = {n: xc.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{ROOT}/{n}")) * inv for n in NESTED}
    for n, m in local.items():
        prim = stage.GetPrimAtPath(f"{ROOT}/{n}")
        x = UsdGeom.Xformable(prim)
        for a in [a.GetName() for a in prim.GetAttributes() if a.GetName().startswith("xformOp")]:
            prim.RemoveProperty(a)
        x.ClearXformOpOrder()
        x.AddTransformOp().Set(m)
        x.SetResetXformStack(True)  # nested rigid bodies; the root sits at the origin, so local = world
    guides = [p.GetPath() for p in stage.TraverseAll() if p.GetName().startswith("grasp_identifier")]
    for path in guides + [Sdf.Path("/Model/Physics/PhysicsScene")]:
        stage.RemovePrim(path)
    stage.GetPrimAtPath("/Model/Physics/Joints/door").GetAttribute("drive:angular:physics:damping").Set(0.0)
    spec = layer.GetPrimAtPath(ROOT)
    schemas = spec.GetInfo("apiSchemas")
    spec.SetInfo("apiSchemas", Sdf.TokenListOp.CreateExplicit(
        list(schemas.GetAddedOrExplicitItems()) + ["PhysxArticulationAPI"]))
    attr = Sdf.AttributeSpec(spec, "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool,
                             Sdf.VariabilityUniform)
    attr.default = False
    bound = materials(stage)
    for n in BIND:
        stage.RemovePrim(f"/Model/Physics/Materials/{n}")
    keypad = keypad_uv(stage)
    tex = textures(stage, src, vdir)
    layer.Export(str(vdir / "object.usda"))
    return {"bound": bound, "textures": tex, "time_samples_removed": samples, "keypad_uv": keypad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    vdir = args.out / NAME
    vdir.mkdir(parents=True)
    source_sha = {str(p.relative_to(args.src)): sha(p) for p in sorted((args.src / "simready_usd").rglob("*.usda"))}
    info = bake(args.src, vdir)
    rec = {"batch": BATCH, "variants": [{
        "name": NAME, "review_status": "pending",
        "source": {"key": "nvidia_simready_hf", "id": "ForgeCAD/simready-assets microwave_oven", "revision": REVISION,
                   "sha256": source_sha},
        "license": {"source": "nvidia_simready_hf", "license": "CC-BY-4.0", "attribution": "ForgeCAD"},
        "friction": FRICTION, **info,
        "usd": {"path": f"{NAME}/object.usda", "sha256": sha(vdir / "object.usda")},
    }]}
    (args.out / "variants.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
    (args.out / "variants.json.sha256").write_text(sha(args.out / "variants.json") + "  variants.json\n")
    shutil.copyfile(__file__, args.out / "build_microwave_assets.py")
    print(json.dumps({NAME: rec["variants"][0]["usd"]["sha256"], **{k: info[k] for k in ("bound", "textures", "keypad_uv")},
                      "time_samples": len(info["time_samples_removed"])}, indent=1))


if __name__ == "__main__":
    main()
