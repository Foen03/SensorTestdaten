"""Fertige USD-Szene als Dreiecke laden (sichtbare Geometrie oder Kollisionskoerper) - Grundlage der Pruefungen."""
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdSemantics, UsdShade


def cylinder(r, h, axis, n=16):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    p = np.r_[np.c_[c, np.full(n, -h / 2)], np.c_[c, np.full(n, h / 2)], [[0, 0, -h / 2], [0, 0, h / 2]]]
    i = np.arange(n)
    j = (i + 1) % n
    f = np.r_[np.c_[i, j, j + n], np.c_[i, j + n, i + n], np.c_[j, i, np.full(n, 2 * n)], np.c_[i + n, j + n, np.full(n, 2 * n + 1)]]
    if axis == "X":
        p = p[:, [2, 0, 1]]
    if axis == "Y":
        p = p[:, [1, 2, 0]]
    return p, f


CUBE = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
CUBE_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def load(path, time=Usd.TimeCode.Default(), collision=False):
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache(time)
    out = []
    for prim in stage.Traverse():
        img = UsdGeom.Imageable(prim)
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Cylinder)):
            continue
        wanted = prim.HasAPI(UsdPhysics.CollisionAPI) if collision else img.ComputePurpose() in ("default", "render")
        if not wanted:
            continue
        uv = None
        if prim.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(prim)
            p, idx = np.array(m.GetPointsAttr().Get()), np.array(m.GetFaceVertexIndicesAttr().Get())
            n = np.array(m.GetFaceVertexCountsAttr().Get())
            assert (n == n[0]).all()
            f = idx.reshape(-1, n[0])
            if n[0] == 4:
                f = np.r_[f[:, [0, 1, 2]], f[:, [0, 2, 3]]]
            v = UsdGeom.PrimvarsAPI(m).GetPrimvar("st")
            uv = np.array(v.Get()) if v.HasValue() else None
        elif prim.IsA(UsdGeom.Cube):
            p, f = CUBE * UsdGeom.Cube(prim).GetSizeAttr().Get(), CUBE_F
        else:
            c = UsdGeom.Cylinder(prim)
            p, f = cylinder(c.GetRadiusAttr().Get(), c.GetHeightAttr().Get(), c.GetAxisAttr().Get())
        M = np.array(cache.GetLocalToWorldTransform(prim))
        p = p @ M[:3, :3] + M[3, :3]
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        tex, col = None, (0.5, 0.5, 0.5)
        if mat:
            s = mat.ComputeSurfaceSource()[0]
            d = s.GetInput("diffuseColor")
            if d.HasConnectedSource():
                src = UsdShade.Shader(d.GetConnectedSources()[0][0].source.GetPrim())
                tex = src.GetInput("file").Get().resolvedPath
            else:
                col = tuple(d.Get())
        lab = None
        q = prim
        while q and not lab:
            a = q.GetAttribute("semantics:labels:class")
            lab = list(a.Get())[0] if a and a.Get() else None
            q = q.GetParent()
        out.append(dict(path=str(prim.GetPath()), p=p.astype("f4"), f=f, uv=uv, tex=tex, color=col, label=lab))
    return stage, out
