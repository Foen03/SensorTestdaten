"""Schritt 5: USD-Szene fuer Isaac Sim schreiben.

5_usd/scene.usda            Wurzel: Einheiten, Physik, Licht, Georeferenz, bindet die Layer ein
5_usd/layers/*.usdc         Boden, Gebaeude, Fahrzeuge, Vegetation, Kleinobjekte
5_usd/layers/trajectory.usdc  aufgezeichnete Fahrt: Zeitcode 6*i = LiDAR-Scan i (60 Zeitcodes/s)
5_usd/textures/
"""
import shutil
import time

import cv2
from pxr import Gf, Kind, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdSemantics, UsdShade, Vt
from scipy import ndimage
from scipy.spatial import ConvexHull

from common import *

LAYERS, TEX = USD / "layers", USD / "textures"
lin = lambda c: Gf.Vec3f(*[float(x) for x in np.where(np.asarray(c) / 255 <= .04045, np.asarray(c) / 255 / 12.92,
                                                      ((np.asarray(c) / 255 + .055) / 1.055) ** 2.4)])
V3 = lambda a: Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a, "f4"))
V2 = lambda a: Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(a, "f4"))
VI = lambda a: Vt.IntArray.FromNumpy(np.ascontiguousarray(a, "i4").ravel())

# Reibwerte sind uebliche Annahmen fuer trockene Flaechen, nicht gemessen
FRICTION = {"asphalt": (0.9, 0.8), "grass": (0.6, 0.5), "solid": (0.7, 0.6)}


def new_layer(name):
    st = Usd.Stage.CreateNew(str(LAYERS / name))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    UsdGeom.Scope.Define(st, "/World/Looks")
    return st


def group(st, path):
    x = UsdGeom.Xform.Define(st, path)
    return x


def label(prim, *names):
    UsdSemantics.LabelsAPI.Apply(prim, "class").CreateLabelsAttr(list(names))


def note(prim, **kw):
    """Herkunft von Massen als Custom-Attribute (recon:*)."""
    for k, v in kw.items():
        t = Sdf.ValueTypeNames.String if isinstance(v, str) else Sdf.ValueTypeNames.Float
        prim.CreateAttribute(f"recon:{k}", t, custom=True).Set(v)


def material(st, name, color=None, texture=None, rough=0.9, metal=0.0, base="none", coating="none", clear=0.0):
    """UsdPreviewSurface plus Material-Tokens fuer den RTX-LiDAR (omni:simready:nonvisual:*)."""
    path = f"/World/Looks/{name}"
    if st.GetPrimAtPath(path):
        return UsdShade.Material.Get(st, path)
    m = UsdShade.Material.Define(st, path)
    s = UsdShade.Shader.Define(st, path + "/Surface")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if clear:
        s.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(clear)
    dc = s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if texture:
        r = UsdShade.Shader.Define(st, path + "/UV")
        r.CreateIdAttr("UsdPrimvarReader_float2")
        r.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        t = UsdShade.Shader.Define(st, path + "/Texture")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"../textures/{texture}")
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        for w in ("wrapS", "wrapT"):
            t.CreateInput(w, Sdf.ValueTypeNames.Token).Set("clamp")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(r.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        dc.ConnectToSource(t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    else:
        dc.Set(lin(color))
    m.CreateSurfaceOutput().ConnectToSource(s.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    p = m.GetPrim()
    p.CreateAttribute("omni:simready:nonvisual:base", Sdf.ValueTypeNames.Token, custom=True).Set(base)
    p.CreateAttribute("omni:simready:nonvisual:coating", Sdf.ValueTypeNames.Token, custom=True).Set(coating)
    p.CreateAttribute("omni:simready:nonvisual:attributes", Sdf.ValueTypeNames.TokenArray, custom=True).Set(["none"])
    return m


def physics_material(st, name):
    path = f"/World/Looks/Physics_{name}"
    m = UsdShade.Material.Define(st, path)
    a = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    a.CreateStaticFrictionAttr(FRICTION[name][0])
    a.CreateDynamicFrictionAttr(FRICTION[name][1])
    a.CreateRestitutionAttr(0.0)
    return m


def bind(prim, mat, phys=None):
    b = UsdShade.MaterialBindingAPI.Apply(prim)
    if mat:
        b.Bind(mat)
    if phys:
        b.Bind(phys, UsdShade.Tokens.weakerThanDescendants, "physics")


def collide(prim, approx=None):
    UsdPhysics.CollisionAPI.Apply(prim)
    if approx:
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approx)


def mesh(st, path, pts, faces, uv=None, normals=None, double=False):
    faces = np.asarray(faces)
    m = UsdGeom.Mesh.Define(st, path)
    pts = np.asarray(pts, "f4")
    m.CreatePointsAttr(V3(pts))
    m.CreateFaceVertexCountsAttr(VI(np.full(len(faces), faces.shape[1])))
    m.CreateFaceVertexIndicesAttr(VI(faces))
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateExtentAttr(V3(np.stack([pts.min(0), pts.max(0)])))
    if uv is not None:
        UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(V2(uv))
    if normals is not None:
        m.CreateNormalsAttr(V3(normals))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if double:
        m.CreateDoubleSidedAttr(True)
    return m


def place(xf, x, y, z, yaw=0.0):
    xf.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
    if yaw:
        xf.AddRotateZOp().Set(float(np.degrees(yaw)))


def box(st, path, center, size, mat, phys=None):
    b = UsdGeom.Cube.Define(st, path)
    b.CreateSizeAttr(1.0)
    b.CreateExtentAttr(V3(np.array([[-.5] * 3, [.5] * 3])))
    b.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in center]))
    b.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in size]))
    bind(b.GetPrim(), mat, phys)
    return b


# ------------------------------------------------------------------------------- Boden
def ground():
    st = new_layer("ground.usdc")
    g = np.load(GEOM / "ground.npz")
    z, roi, grass, lo, cell = g["z"], g["roi"], g["grass"], g["lo"], float(g["cell"])
    i0, j0, step, tile = int(g["i0"]), int(g["j0"]), int(g["step"]), float(g["tile"])
    x = (np.arange(z.shape[0]) + lo[0] + .5) * cell
    y = (np.arange(z.shape[1]) + lo[1] + .5) * cell
    gx, gy = np.gradient(z, cell)
    n = np.dstack([-gx, -gy, np.ones_like(z)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    quad = roi[:-1, :-1] & roi[1:, :-1] & roi[1:, 1:] & roi[:-1, 1:]
    label(group(st, "/World/Ground").GetPrim(), "ground")
    pm = {k: physics_material(st, k) for k in ("asphalt", "grass")}
    count = 0
    for ix, iy in g["tiles"]:
        a, b = i0 + ix * step, j0 + iy * step
        x0, y0 = x[a] - 0.48, y[b] - 0.48
        for kind, sel, sem, nv in (("Paved", False, "road", "asphalt"), ("Grass", True, "terrain", "leaf_grass")):
            q = np.zeros_like(quad)
            q[a:a + step, b:b + step] = quad[a:a + step, b:b + step]
            q &= grass[:-1, :-1] == sel
            i, j = np.where(q)
            if not len(i):
                continue
            c = np.stack([i * z.shape[1] + j, (i + 1) * z.shape[1] + j, (i + 1) * z.shape[1] + j + 1, i * z.shape[1] + j + 1], 1)
            u, f = np.unique(c, return_inverse=True)
            ui, uj = np.unravel_index(u, z.shape)
            p = np.stack([x[ui], y[uj], z[ui, uj]], 1)
            f = f.reshape(-1, 4)
            tri = np.r_[f[:, [0, 1, 2]], f[:, [0, 2, 3]]]
            m = mesh(st, f"/World/Ground/{kind}_{ix}_{iy}", p, tri, (p[:, :2] - [x0, y0]) / tile, n[ui, uj])
            tex = f"ground_{ix}_{iy}.jpg"
            bind(m.GetPrim(), material(st, f"Ground_{ix}_{iy}_{kind}", texture=tex, rough=.95, base=nv),
                 pm["grass" if sel else "asphalt"])
            collide(m.GetPrim(), "none")
            label(m.GetPrim(), sem)
            count += len(tri)
    # Umgebung: grob, extrapoliert
    k = 8
    zz = ndimage.gaussian_filter(z, 8)[::k, ::k]
    core = ndimage.binary_erosion(roi, iterations=3)
    near = ndimage.binary_dilation(roi, iterations=2)[::k, ::k]
    zz = np.where(near, np.minimum(zz, ndimage.minimum_filter(z, 9)[::k, ::k]) - 0.06, zz)
    X, Y = np.meshgrid(x[::k], y[::k], indexing="ij")
    H, W = zz.shape
    i, j = np.meshgrid(np.arange(H - 1), np.arange(W - 1), indexing="ij")
    full = np.minimum.reduceat(np.minimum.reduceat(core, np.arange(0, core.shape[0], k), 0), np.arange(0, core.shape[1], k), 1)[:H - 1, :W - 1]
    i, j = i[~full], j[~full]
    f = np.stack([i * W + j, (i + 1) * W + j, (i + 1) * W + j + 1, i * W + j + 1], 1)
    m = mesh(st, "/World/Ground/Surroundings", np.stack([X, Y, zz], -1).reshape(-1, 3), np.r_[f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    bind(m.GetPrim(), material(st, "Surroundings", color=(118, 121, 104), rough=1.0, base="leaf_grass"), pm["grass"])
    collide(m.GetPrim(), "none")
    label(m.GetPrim(), "terrain")
    note(m.GetPrim(), source="extrapolated")
    st.Save()
    return f"Boden: {count} Dreiecke in {len(g['tiles'])} Kacheln"


# ------------------------------------------------------------------------------- Gebaeude
def buildings():
    st = new_layer("buildings.usdc")
    label(group(st, "/World/Buildings").GetPrim(), "building")
    pm = physics_material(st, "solid")
    F = load_json(GEOM / "buildings.json")
    for i, f in enumerate(F):
        a, b = np.array(f["a"]), np.array(f["b"])
        L = np.linalg.norm(b - a)
        s = np.array(f.get("s", [0, L]))
        top = np.array(f.get("top", [f["z1"]] * 2))
        k = len(s)
        xy = a + (s / L)[:, None] * (b - a)
        p = np.r_[np.c_[xy, np.full(k, f["z0"])], np.c_[xy, top]]
        q = np.arange(k - 1)
        fc = np.stack([q, q + 1, q + 1 + k, q + k], 1)
        u = (b - a) / L
        side = f.get("side", 1.0)                             # Kameraseite relativ zur Normalen (-uy, ux)
        if side > 0:                                          # Vorderseite zum Betrachter
            fc = fc[:, ::-1]
        nrm = np.array([-u[1], u[0], 0]) * side
        uv = None
        if "texture" in f:
            uv = np.c_[np.r_[s, s] / f["tex_w"], (p[:, 2] - f["z0"]) / f["tex_h"]]
            mat = material(st, f"Facade_{i:02d}", texture=f["texture"], rough=.7, base="concrete")
        else:
            mat = material(st, "Facade_plain", color=(140, 142, 146), rough=.8, base="concrete")
        m = mesh(st, f"/World/Buildings/Facade_{i:02d}", p, np.r_[fc[:, [0, 1, 2]], fc[:, [0, 2, 3]]], uv,
                 np.repeat(nrm[None], len(p), 0), double=True)
        bind(m.GetPrim(), mat, pm)
        collide(m.GetPrim(), "none")
        label(m.GetPrim(), "building")
        note(m.GetPrim(), top_from=f.get("top_from", "lidar"), plane_rms_m=f["rms"], texture_observed=f.get("observed", 0.0))
    st.Save()
    return f"Gebaeude: {len(F)} Fassaden"


# ------------------------------------------------------------------------------- Autos
def car_mesh(c):
    """Karosserie als Loft entlang der gemessenen Dachlinie; Rueckgabe Lack- und Glasflaechen."""
    L, W, H = c["length"], c["width"], c["height"]
    r = np.array(c["roof"])
    t = np.unique(np.r_[0, .012, .03, .048, np.linspace(.07, .93, 34), .965, .988, 1])
    roof = np.interp(t, np.linspace(0, 1, len(r)), r)
    belt = min(0.64 * H, 0.98 if H < 1.9 else 1.15)
    end = np.minimum(t, 1 - t) * L
    half = W / 2 * (1 - .20 * np.exp(-end / .10) - .05 * np.exp(-end / .45))      # gerundete Ecken
    low = .20 + .16 * np.exp(-end / .16)
    rings = []
    for x, h, w, zl in zip((t - .5) * L, roof, half, low):
        zb = min(belt, h - .05)
        in_ = .15 * W * np.clip((h - zb) / .55, 0, 1)         # Einzug der Seitenscheiben
        y = [0, w * .85, w, w, w - .015, w - .55 * in_ - .02, w - in_ - .06, (w - in_) * .55, 0]
        z = [zl, zl, zl + .10, .55 * zb + .45 * zl, zb, zb + .55 * (h - zb), h - .035, h, h + .01]
        rings.append(np.stack([np.full(9, x), y, z], 1))
    R = np.array(rings)
    R = np.concatenate([R, R[:, -2:0:-1] * [1, -1, 1]], 1)       # rechte Seite gespiegelt
    n, m = R.shape[:2]
    p = R.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
    i, j = i.ravel(), j.ravel()
    k = (j + 1) % m
    f = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + k, i * m + k], 1)
    # Glas: Flaechen oberhalb der Guertellinie, die nicht Dach sind
    up = roof[i] > belt + .22
    slope = abs(np.gradient(roof, t * L))[i] > .28
    sidej = np.isin(j, [4, 5, m - 6, m - 5])
    topj = np.isin(j, [6, 7, 8, 9])
    zmid = p[f][:, :, 2].mean(1)
    pillar = np.isin(i, [np.argmin(abs(t - q)) for q in (.30, .50)])
    glass = (sidej & up & ~pillar) | (topj & slope & (zmid > belt + .04) & (zmid < H - .06))
    caps = [[0 * m + q for q in range(m)], [(n - 1) * m + q for q in range(m)]]
    capf = [[caps[0][0], caps[0][q + 1], caps[0][q]] for q in range(1, m - 1)] + [[caps[1][0], caps[1][q], caps[1][q + 1]] for q in range(1, m - 1)]
    tri = lambda q: np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    paint = np.r_[tri(f[~glass]), np.array(capf)]
    # Orientierung nach aussen sicherstellen
    def outward(fc):
        v = p[fc]
        nn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        flip = (nn * (v.mean(1) - [0, 0, .5 * H])).sum(1) < 0
        fc = fc.copy()
        fc[flip] = fc[flip][:, ::-1]
        return fc
    return p, outward(paint), outward(tri(f[glass])) if glass.any() else np.zeros((0, 3), int), belt


def compact(p, f):
    u, k = np.unique(f, return_inverse=True)
    return p[u], k.reshape(f.shape)


def vehicles():
    st = new_layer("vehicles.usdc")
    label(group(st, "/World/Vehicles").GetPrim(), "vehicle")
    pm = physics_material(st, "solid")
    glass = material(st, "CarGlass", color=(28, 32, 38), rough=.08, base="clear_glass", clear=1.0)
    tire = material(st, "Tire", color=(24, 24, 25), rough=.95, base="rubber")
    rim = material(st, "Rim", color=(150, 152, 156), rough=.35, metal=.8, base="aluminum")
    red = material(st, "TailLight", color=(150, 14, 16), rough=.2, base="plastic")
    white = material(st, "HeadLight", color=(225, 228, 232), rough=.15, base="plastic")
    cars = load_json(GEOM / "objects.json")["cars"]
    from refine import prepare, project
    models = prepare(cars, car_mesh)
    photos = project(models)
    for n, c in enumerate(cars):
        path = f"/World/Vehicles/Car_{n:02d}"
        x = group(st, path)
        place(x, c["x"], c["y"], c["z"], c["yaw"])
        Usd.ModelAPI(x.GetPrim()).SetKind(Kind.Tokens.component)
        label(x.GetPrim(), "car")
        note(x.GetPrim(), length_from=c["length_from"], width_from=c["width_from"], roof_measured=c["roof_measured"],
             voxels=float(c["n_voxels"]))
        L, W, H = c["length"], c["width"], c["height"]
        p, fp, fg, belt, _ = models[n]
        uv, seen, texture = next(photos)
        offset = 0
        paint = material(st, f"Paint_{n:02d}", color=c["rgb"], rough=.32, metal=.15, base="steel", coating="paint_clearcoat", clear=.6)
        for name, f, mt in (("Body", fp, paint), ("Glass", fg, glass)):
            sel = seen[offset:offset+len(f)]
            if (~sel).any():
                q, g = compact(p, f[~sel])
                bind(mesh(st, f"{path}/{name}", q, g, double=True).GetPrim(), mt)
            if sel.any():
                stuv = uv[offset:offset+len(f)][sel].reshape(-1,2)
                q = p[f[sel]].reshape(-1,3)
                mt = material(st, f"Photo{name}_{n:02d}", texture=texture,
                              rough=.42 if name=="Body" else .22,
                              base="steel" if name=="Body" else "clear_glass")
                bind(mesh(st, f"{path}/{name}Photo", q, np.arange(len(q)).reshape(-1,3), stuv, double=True).GetPrim(), mt)
            offset += len(f)
        rad = .33 if H < 1.9 else .35
        for w, (sx, sy) in enumerate(((.305, 1), (.305, -1), (-.295, 1), (-.295, -1))):
            for part, r, d, off, mt in (("Tire", rad, .22, .095, tire), ("Rim", rad * .64, .225, .095, rim)):
                cy = UsdGeom.Cylinder.Define(st, f"{path}/{part}_{w}")
                cy.CreateAxisAttr("Y"), cy.CreateRadiusAttr(r), cy.CreateHeightAttr(d)
                cy.CreateExtentAttr(V3(np.array([[-r, -d / 2, -r], [r, d / 2, r]])))
                cy.AddTranslateOp().Set(Gf.Vec3d(sx * L, sy * (W / 2 - off), rad))
                bind(cy.GetPrim(), mt, pm if part == "Tire" else None)
                if part == "Tire":
                    collide(cy.GetPrim())
        for sy in (() if seen.any() else (1, -1)):
            for part, sx, mt, hz in (("Tail", -1, red, .86 * belt), ("Head", 1, white, .74 * belt)):
                b = UsdGeom.Cube.Define(st, f"{path}/{part}_{'L' if sy > 0 else 'R'}")
                b.CreateSizeAttr(1.0)
                b.CreateExtentAttr(V3(np.array([[-.5] * 3, [.5] * 3])))
                b.AddTranslateOp().Set(Gf.Vec3d(sx * (L / 2 - .045), sy * (W / 2 - .30), float(hz)))
                b.AddScaleOp().Set(Gf.Vec3f(.10, .30, .12))
                bind(b.GetPrim(), mt)
        # Kollision: zwei konvexe Huellen (Unterbau, Kabine), unsichtbar
        for name, sel in (("CollisionBody", p[:, 2] <= belt + .02), ("CollisionCabin", p[:, 2] >= belt - .12)):
            q = p[sel]
            if name == "CollisionBody":
                q = np.r_[q, q * [.96, 1, 0] + [0, 0, .16]]
            if len(q) < 8 or np.ptp(q[:, 2]) < .05:
                continue
            h = ConvexHull(q)
            v, f = compact(q, h.simplices)
            m = mesh(st, f"{path}/{name}", v, f)
            m.CreatePurposeAttr(UsdGeom.Tokens.guide)
            collide(m.GetPrim(), "convexHull")
            bind(m.GetPrim(), None, pm)
    buses = load_json(GEOM / "objects.json")["buses"]
    for n, c in enumerate(buses):
        path = f"/World/Vehicles/Bus_{n:02d}"
        x = group(st, path)
        place(x, c["x"], c["y"], c["z"], c["yaw"])
        Usd.ModelAPI(x.GetPrim()).SetKind(Kind.Tokens.component)
        label(x.GetPrim(), "bus")
        L, W, H = c["length"], c["width"], c["height"]
        paint = material(st, f"BusPaint_{n:02d}", color=c["rgb"], rough=.35, metal=.1, base="steel", coating="paint", clear=.4)
        roof = material(st, f"BusRoof_{n:02d}", color=c["rgb_roof"], rough=.5, base="steel", coating="paint")
        for part, z0, z1, inset, mt in (("Lower", .32, 1.35, 0, paint), ("Windows", 1.35, H - .45, .02, glass), ("Roof", H - .45, H, 0, roof)):
            box(st, f"{path}/{part}", (0, 0, (z0 + z1) / 2), (L - 2 * inset, W - 2 * inset, z1 - z0), mt)
        for w, (sx, sy) in enumerate(((.5 * L - 2.7, 1), (.5 * L - 2.7, -1), (-.5 * L + 3.4, 1), (-.5 * L + 3.4, -1))):
            cy = UsdGeom.Cylinder.Define(st, f"{path}/Tire_{w}")
            cy.CreateAxisAttr("Y"), cy.CreateRadiusAttr(.48), cy.CreateHeightAttr(.3)
            cy.CreateExtentAttr(V3(np.array([[-.48, -.15, -.48], [.48, .15, .48]])))
            cy.AddTranslateOp().Set(Gf.Vec3d(sx, sy * (W / 2 - .14), .48))
            bind(cy.GetPrim(), tire, pm)
            collide(cy.GetPrim())
        b = box(st, f"{path}/Collision", (0, 0, .5 * H + .1), (L, W, H - .2), None, pm)
        b.CreatePurposeAttr(UsdGeom.Tokens.guide)
        collide(b.GetPrim())
    st.Save()
    return f"Fahrzeuge: {len(cars)} Autos, {len(buses)} Bus(se)"


# ------------------------------------------------------------------------------- Vegetation und Rest
def palette():
    """Farbpalette 32x32x32 als Textur: ein Texel je Farbe, robuster als Vertexfarben-Shader."""
    v = np.arange(32768)
    c = np.stack([v >> 10, (v >> 5) & 31, v & 31], 1) * 255 // 31
    cv2.imwrite(str(TEX / "palette.png"), c.reshape(128, 256, 3).astype("u1")[::-1, :, ::-1])


def pal_uv(rgb):
    q = np.clip(np.asarray(rgb, int) * 31 // 255, 0, 31)
    k = (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]
    return np.stack([(k % 256 + .5) / 256, (k // 256 + .5) / 128], 1)


def vegetation():
    st = new_layer("vegetation.usdc")
    label(group(st, "/World/Vegetation").GetPrim(), "vegetation")
    pm = physics_material(st, "solid")
    bark = material(st, "Bark", color=(92, 84, 76), rough=1.0, base="bark")
    leaf = material(st, "Foliage", texture="palette.png", rough=1.0, base="leaf_grass")
    O, D = load_json(GEOM / "objects.json"), np.load(GEOM / "objects.npz")
    v, rgb, grp, nt = D["leaf_v"].reshape(-1, 4, 3), D["leaf_rgb"], D["leaf_group"], int(D["n_trees"])
    scale = np.load(GEOM / "leaf_scale.npy")
    center = v.mean(1,keepdims=True)
    v = center + (v-center)*scale[:,None,None]
    order = np.argsort(grp, kind="stable")
    ids, st_ = np.unique(grp[order], return_index=True)
    ends = np.r_[st_[1:], len(order)]
    small = []

    def crown(path, sel):
        q = v[sel].reshape(-1, 3)
        m = mesh(st, path, q, np.arange(len(q)).reshape(-1, 4), np.repeat(pal_uv(rgb[sel]), 4, 0), double=True)
        bind(m.GetPrim(), leaf)
        label(m.GetPrim(), "vegetation")
        return m

    done = set()
    for g, a, b in zip(ids, st_, ends):
        sel = order[a:b]
        if g < nt:
            done.add(int(g))
            tree(st, int(g), O["trees"][g], bark, pm)
            crown(f"/World/Vegetation/Tree_{g:03d}/Crown", sel)
        elif len(sel) >= 60:
            crown(f"/World/Vegetation/Shrub_{g - nt:03d}", sel)
        else:
            small.append(sel)
    for g in set(range(nt)) - done:
        tree(st, g, O["trees"][g], bark, pm)
    if small:
        crown("/World/Vegetation/Scattered", np.concatenate(small))
    st.Save()
    return f"Vegetation: {nt} Baeume, {len(v)} Laubflaechen"


def tree(st, g, t, bark, pm):
    path = f"/World/Vegetation/Tree_{g:03d}"
    x = group(st, path)
    place(x, 0, 0, 0)
    Usd.ModelAPI(x.GetPrim()).SetKind(Kind.Tokens.component)
    label(x.GetPrim(), "tree")
    # Stamm: Zylinder bis in die Krone, Radius gemessen
    h = float(np.clip(t["crown_base"] + .4, 1.5, max(t["top"], 1.6)))
    c = UsdGeom.Cylinder.Define(st, path + "/Trunk")
    c.CreateAxisAttr("Z"), c.CreateRadiusAttr(t["radius"]), c.CreateHeightAttr(h + .2)
    c.CreateExtentAttr(V3(np.array([[-t["radius"], -t["radius"], -h / 2 - .1], [t["radius"], t["radius"], h / 2 + .1]])))
    c.AddTranslateOp().Set(Gf.Vec3d(t["x"], t["y"], t["z"] + h / 2 - .1))
    bind(c.GetPrim(), bark, pm)
    collide(c.GetPrim())
    label(c.GetPrim(), "tree")
    if t["top"] - h > 1.0:
        r2, h2 = .5 * t["radius"], .55 * (t["top"] - h)
        u = UsdGeom.Cylinder.Define(st, path + "/Leader")
        u.CreateAxisAttr("Z"), u.CreateRadiusAttr(r2), u.CreateHeightAttr(h2)
        u.CreateExtentAttr(V3(np.array([[-r2, -r2, -h2 / 2], [r2, r2, h2 / 2]])))
        u.AddTranslateOp().Set(Gf.Vec3d(t["x"], t["y"], t["z"] + h + h2 / 2 - .05))
        bind(u.GetPrim(), bark)
    note(x.GetPrim(), trunk_radius_m=t["radius"], trunk_radius_from=t["radius_from"], height_m=t["top"])


def furniture():
    st = new_layer("furniture.usdc")
    group(st, "/World/Furniture")
    pm = physics_material(st, "solid")
    O, D = load_json(GEOM / "objects.json"), np.load(GEOM / "objects.npz")
    for n, p in enumerate(O["poles"]):
        c = UsdGeom.Cylinder.Define(st, f"/World/Furniture/Pole_{n:03d}")
        r, h = p["radius"], p["height"]
        c.CreateAxisAttr("Z"), c.CreateRadiusAttr(r), c.CreateHeightAttr(h + .1)
        c.CreateExtentAttr(V3(np.array([[-r, -r, -h / 2 - .05], [r, r, h / 2 + .05]])))
        c.AddTranslateOp().Set(Gf.Vec3d(p["x"], p["y"], p["z"] + h / 2 - .05))
        bind(c.GetPrim(), material(st, "PoleSteel", color=(142, 150, 155), rough=.5, metal=.3, base="steel", coating="paint"), pm)
        collide(c.GetPrim())
        label(c.GetPrim(), "pole" if h > 1.6 else "bollard")
    for n, w in enumerate(O["walls"]):
        b = UsdGeom.Cube.Define(st, f"/World/Furniture/Wall_{n:02d}")
        b.CreateSizeAttr(1.0)
        b.CreateExtentAttr(V3(np.array([[-.5] * 3, [.5] * 3])))
        place(b, w["x"], w["y"], w["z"] + w["height"] / 2 - .1, w["yaw"])
        b.AddScaleOp().Set(Gf.Vec3f(w["length"], w["thickness"], w["height"] + .2))
        bind(b.GetPrim(), material(st, f"Wall_{n:02d}", color=w["rgb"], rough=.9, base="concrete"), pm)
        collide(b.GetPrim())
        label(b.GetPrim(), w.get("label", "wall"))
        note(b.GetPrim(), thickness_from=w["thickness_from"])
    for n, b in enumerate(O["blocks"]):
        m = mesh(st, f"/World/Furniture/Block_{n:03d}", b["points"], b["faces"])
        bind(m.GetPrim(), material(st, f"Block_{n:03d}", color=b["rgb"], rough=1.0, base="stone"), pm)
        collide(m.GetPrim(), "convexHull")
        label(m.GetPrim(), "obstacle")
    q = D["surfel_v"]
    m = mesh(st, "/World/Furniture/Unclassified", q, np.arange(len(q)).reshape(-1, 4), np.repeat(pal_uv(D["surfel_rgb"]), 4, 0), double=True)
    bind(m.GetPrim(), material(st, "Palette", texture="palette.png", rough=.9, base="concrete"))
    label(m.GetPrim(), "unclassified")
    st.Save()
    return f"Kleinobjekte: {len(O['poles'])} Masten/Poller, {len(O['walls'])} Mauern, {len(O['blocks'])} Bloecke"


# ------------------------------------------------------------------------------- Trajektorie
def timeline(st, n_scans):
    """60 Zeitcodes/s: Isaac Sim rueckt je Bild um 1/timeCodesPerSecond vor und setzt den Wert in Skripten selbst auf 60."""
    st.SetStartTimeCode(0), st.SetEndTimeCode((n_scans - 1) * CODES_PER_SCAN)
    st.SetTimeCodesPerSecond(10 * CODES_PER_SCAN), st.SetFramesPerSecond(10 * CODES_PER_SCAN)


def lens(cam, info, w, h):
    """Kameramodell des Rohbilds.

    Isaac Sim liest das OpenCV-Schema (samt Verzeichnung) und ignoriert dann Brennweite und Apertur. Diese stehen
    daneben fuer Programme ohne das Schema: gleiche Kamera ohne Verzeichnung, mit quadratischen Pixeln."""
    K, D = np.array(info["K"]), info["D"]
    p, val = cam.GetPrim(), Sdf.ValueTypeNames
    p.AddAppliedSchema("OmniLensDistortionOpenCvPinholeAPI")
    p.CreateAttribute("omni:lensdistortion:model", val.Token, custom=False).Set("opencvPinhole")
    p.CreateAttribute("omni:lensdistortion:opencvPinhole:imageSize", val.Int2, custom=False).Set(Gf.Vec2i(int(w), int(h)))
    for k, v in zip(("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"), (K[0, 0], K[1, 1], K[0, 2], K[1, 2], *D)):
        p.CreateAttribute(f"omni:lensdistortion:opencvPinhole:{k}", val.Float, custom=False).Set(float(v))
    f, foc = 10.0, float(np.sqrt(K[0, 0] * K[1, 1]))              # nur Verhaeltnis Brennweite/Apertur zaehlt
    cam.CreateFocalLengthAttr(f)
    cam.CreateHorizontalApertureAttr(float(f * w / foc))
    cam.CreateVerticalApertureAttr(float(f * h / foc))
    cam.CreateHorizontalApertureOffsetAttr(float(f * (w / 2 - K[0, 2]) / foc))
    cam.CreateVerticalApertureOffsetAttr(float(f * (K[1, 2] - h / 2) / foc))
    cam.CreateClippingRangeAttr(Gf.Vec2f(.05, 1000))


def trajectory():
    st = new_layer("trajectory.usdc")
    s, S = np.load(SLAM / "trajectory.npz"), Scans()
    cal = load_json(EXTRACT / "calibration.json")
    z_ref = float(np.load(GEOM / "ground.npz")["z_ref"])
    X = s["T_ins_lidar"]
    T_cam_lidar = load_camera()[0]                                     # Schritt 2b
    Tc = X @ inv(T_cam_lidar)
    t = S.stamp + 0.043
    T = Trajectory(s["t"], s["T"])(t) @ s["T_ins_base_tf"]             # base_link
    T[:, 2, 3] -= z_ref
    Tb = inv(s["T_ins_base_tf"])
    rig = group(st, "/World/EgoRig")
    tr, ro = rig.AddTranslateOp(), rig.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] *= -1
    for i in range(len(t)):
        tr.Set(Gf.Vec3d(*T[i, :3, 3].tolist()), i * CODES_PER_SCAN)
        ro.Set(Gf.Quatf(float(q[i, 3]), *[float(v) for v in q[i, :3]]), i * CODES_PER_SCAN)

    def frame(x, M):
        x.AddTranslateOp().Set(Gf.Vec3d(*M[:3, 3].tolist()))
        w = Rotation.from_matrix(M[:3, :3]).as_quat()
        x.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(Gf.Quatf(float(w[3]), *[float(v) for v in w[:3]]))

    frame(group(st, "/World/EgoRig/rslidar"), Tb @ X)
    frame(group(st, "/World/EgoRig/imu_link"), Tb @ se3(Rotation.from_euler("y", 90, degrees=True), [0, 0, 0]))
    cam = UsdGeom.Camera.Define(st, "/World/EgoRig/pylon_camera")
    frame(cam, Tb @ Tc @ se3(Rotation.from_euler("x", 180, degrees=True), [0, 0, 0]))     # optisch -> USD (-Z voraus)
    lens(cam, load_json(SLAM / "camera_calibration.json")["camera_info_refined"], *cal["image_size"])
    c = UsdGeom.BasisCurves.Define(st, "/World/EgoPath")
    P = T[::2, :3, 3] - [0, 0, .75]
    c.CreatePointsAttr(V3(P)), c.CreateCurveVertexCountsAttr([len(P)]), c.CreateTypeAttr("linear")
    c.CreateWidthsAttr([0.06]), c.SetWidthsInterpolation("constant"), c.CreatePurposeAttr("guide")
    c.CreateDisplayColorAttr([Gf.Vec3f(1, .1, .05)])
    c.CreateExtentAttr(V3(np.stack([P.min(0) - .03, P.max(0) + .03])))
    timeline(st, len(t))
    st.Save()
    return f"Trajektorie: {len(t)} Posen"


def root(n_scans):
    st = Usd.Stage.CreateNew(str(USD / "scene.usda"))
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
    w = UsdGeom.Xform.Define(st, "/World")
    st.SetDefaultPrim(w.GetPrim())
    st.GetRootLayer().subLayerPaths = [f"./layers/{x}.usdc" for x in ("trajectory", "furniture", "vegetation", "vehicles", "buildings", "ground")]
    ph = UsdPhysics.Scene.Define(st, "/World/PhysicsScene")
    ph.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)), ph.CreateGravityMagnitudeAttr(9.81)
    d = UsdLux.DomeLight.Define(st, "/World/Lights/Sky")
    d.CreateIntensityAttr(900), d.CreateColorAttr(Gf.Vec3f(.93, .96, 1.0))
    s = UsdLux.DistantLight.Define(st, "/World/Lights/Sun")
    s.CreateIntensityAttr(600), s.CreateAngleAttr(12.0), s.AddRotateXYZOp().Set(Gf.Vec3f(48, 0, 25))
    timeline(st, n_scans)
    o = load_json(EXTRACT / "calibration.json")["origin_lat_lon_ellipsoidal_height"]
    st.GetRootLayer().customLayerData = {"georeference": {
        "frame": "local ENU: +X east, +Y north, +Z up", "origin_latitude_deg": o[0], "origin_longitude_deg": o[1],
        "origin_ellipsoidal_height_m": o[2] + float(np.load(GEOM / "ground.npz")["z_ref"]), "datum": "WGS84"},
        "source": {"recording": MCAP.name, "time_code_0_unix_s": float(Scans().stamp[0] + 0.043), "time_codes_per_lidar_scan": CODES_PER_SCAN}}
    st.Save()


def main():
    t0 = time.time()
    for d in (LAYERS, TEX):
        d.mkdir(parents=True, exist_ok=True)
    # nur selbst erzeugte Dateien ersetzen, eigene Ergaenzungen in 5_usd/ bleiben erhalten
    for f in [USD / "scene.usda", *TEX.glob("auto_*.jpg"), *TEX.glob("ground_*.jpg"), *TEX.glob("facade_*.jpg"),
              *(LAYERS / f"{n}.usdc" for n in ("ground", "buildings", "vehicles", "vegetation", "furniture", "trajectory"))]:
        f.unlink(missing_ok=True)
    for f in (GEOM / "textures").glob("*.jpg"):
        shutil.copy(f, TEX / f.name)
    palette()
    for fn in (ground, buildings, vehicles, vegetation, furniture, trajectory):
        print(f"[{time.time() - t0:4.1f} s] {fn()}", flush=True)
    root(len(Scans()))
    size = sum(f.stat().st_size for f in USD.rglob("*") if f.is_file()) / 1e6
    print(f"[{time.time() - t0:4.1f} s] {USD / 'scene.usda'}  ({size:.0f} MB gesamt)")


if __name__ == "__main__":
    main()
