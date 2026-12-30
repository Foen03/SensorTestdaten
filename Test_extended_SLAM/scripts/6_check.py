"""Pruefung der fertigen USD: Regelkonformitaet, Physik-Schemas, simulierter LiDAR gegen echte Scans."""
import collections
import sys

import cv2
import embreex.mesh_construction
import embreex.rtcore_scene
import pyvista as pv
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, UsdValidation

from common import *
from usd_load import load

SCENE = USD / "scene.usda"


def structure(stage):
    # alle mitgelieferten OpenUSD-Pruefregeln (Komposition, Geometrie, Shader, Physik ...)
    reg = UsdValidation.ValidationRegistry()
    val = reg.GetOrLoadAllValidators()
    err = UsdValidation.ValidationContext(val).Validate(stage)
    print(f"USD-Pruefer: {len(val)} Regeln, {len(err)} Meldungen")
    for (n, m), k in collections.Counter((str(e.GetType()).split(".")[-1], e.GetMessage()[:170]) for e in err).most_common(8):
        print(f"    {k}x {n}: {m}")
    _, _, missing = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(SCENE)))
    print("nicht aufloesbare Verweise:", len(missing))
    print("Einheit m:", UsdGeom.GetStageMetersPerUnit(stage), " oben:", UsdGeom.GetStageUpAxis(stage), " defaultPrim:", stage.GetDefaultPrim().GetPath())
    n = collections.Counter()
    for p in stage.Traverse():
        n["Prims"] += 1
        if p.HasAPI(UsdPhysics.CollisionAPI):
            n["Kollisionsformen"] += 1
            m, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")
            n["davon ohne Reibmaterial"] += not (m and m.GetPrim().HasAPI(UsdPhysics.MaterialAPI))
        n["RigidBodies"] += p.HasAPI(UsdPhysics.RigidBodyAPI)
        n["PhysicsScene"] += p.IsA(UsdPhysics.Scene)
        if p.IsA(UsdGeom.Mesh):
            ok, why = UsdGeom.Mesh.ValidateTopology(*(UsdGeom.Mesh(p).GetFaceVertexIndicesAttr().Get(), UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get(),
                                                      len(UsdGeom.Mesh(p).GetPointsAttr().Get())))
            n["Netze mit Topologiefehler"] += not ok
            n["Geometrie ohne Material"] += not UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0] and UsdGeom.Imageable(p).ComputePurpose() == "default"
    print(dict(n))
    # so liest der OpenUSD-Physikparser die Szene ein
    r = UsdPhysics.UsdPhysicsLoadStageFromPrimRange(stage, ["/World"])
    print("Physikparser: " + ", ".join(f"{str(k).split('.')[-1]} {sum(d.isValid for d in v[1])} von {len(v[0])} gueltig" for k, v in r.items()))


def drivable(stage):
    """Ist die Szene befahrbar? Betrachtet nur Kollisionskoerper, also das, was die Physik sieht."""
    _, parts = load(SCENE, collision=True)
    floor = [q for q in parts if q["path"].startswith("/World/Ground/")]
    rest = [q for q in parts if not q["path"].startswith("/World/Ground/")]

    def soup(qs):
        k = np.cumsum([0] + [len(q["p"]) for q in qs])
        return np.concatenate([q["p"] for q in qs]), np.concatenate([q["f"] + a for q, a in zip(qs, k)])
    V, F = soup(floor)
    nz = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 2]
    sc = embreex.rtcore_scene.EmbreeScene()
    embreex.mesh_construction.TriangleMesh(sc, V.astype("f4"), F.astype("i4"))

    def height(xy):
        o = np.c_[xy, np.full(len(xy), 50.0)].astype("f4")
        h = sc.run(o, np.tile(np.array([[0, 0, -1]], "f4"), (len(o), 1)), query="INTERSECT", output=True)
        return np.where(h["primID"] >= 0, 50.0 - h["tfar"], np.nan)
    cache = [np.array(UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/EgoRig/{n}")).ComputeLocalToWorldTransform(i))[3, :3]
             for n in ("rslidar",) for i in range(0, int(stage.GetEndTimeCode()) + 1, CODES_PER_SCAN)]
    P = np.array(cache)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
    at = np.arange(0, s[-1], 0.1)
    path = np.c_[np.interp(at, s, P[:, 0]), np.interp(at, s, P[:, 1])]
    zs, z = P[:, 2] - height(P[:, :2]), height(path)
    # Boden in 15 m Umkreis des Wegs lueckenlos? 10-cm-Raster
    x0, x1 = path.min(0) - 15, path.max(0) + 15
    g = np.stack(np.meshgrid(np.arange(x0[0], x1[0], .1), np.arange(x0[1], x1[1], .1), indexing="ij"), -1).reshape(-1, 2)
    print("\nBefahrbarkeit (Kollisionskoerper)")
    print(f"   Boden: {len(F)} Dreiecke, davon {np.mean(nz > 0) * 100:.2f} % mit Normale nach oben; Loecher im Umkreis von 15 m: {np.isnan(height(g)).sum()} von {len(g)} Rasterpunkten")
    print(f"   Weg {s[-1]:.0f} m: groesste Stufe auf 10 cm {np.nanmax(abs(np.diff(z))) * 100:.1f} cm; LiDAR-Hoehe ueber USD-Boden {np.nanmedian(zs):.3f} m (5-95 %: {np.nanpercentile(zs, 5):.3f} bis {np.nanpercentile(zs, 95):.3f})")
    V, F = soup(rest)
    own = np.concatenate([np.full(len(q["f"]), i) for i, q in enumerate(rest)])
    pl = pv.PolyData(V.astype("f4"), np.c_[np.full(len(F), 3), F].ravel())
    best = []
    for h in (.2, .5, .8, 1.1, 1.4):
        w = np.c_[path[::2], z[::2] + h]
        cell, c = pl.find_closest_cell(w, return_closest_point=True)
        best.append(np.c_[np.linalg.norm((c - w)[:, :2], axis=1) + 9 * (abs(c - w)[:, 2] > .15), own[cell], w[:, :2]])
    b = np.concatenate(best)
    near = {}
    for d, o, x, y in b[np.argsort(b[:, 0])]:
        near.setdefault(int(o), (d, x, y))
    print("   engste Stellen zwischen Fahrlinie (LiDAR-Mitte) und Hindernis: " + "; ".join(
        f"{d:.2f} m {rest[o]['path'].replace('/World/', '')} bei ({x:.0f},{y:.0f})" for o, (d, x, y) in list(near.items())[:4]))


def camera(stage, step=100):
    """Kameramodell und -lage aus der USD gegen die Kalibrierkette: wo landen echte LiDAR-Punkte im Rohbild?"""
    prim = stage.GetPrimAtPath("/World/EgoRig/pylon_camera")
    a = {k: prim.GetAttribute(f"omni:lensdistortion:opencvPinhole:{k}").Get() for k in ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "imageSize")}
    w, h = a["imageSize"]
    K = np.array([[a["fx"], 0, a["cx"]], [0, a["fy"], a["cy"]], [0, 0, 1]])
    D = np.array([a[k] for k in ("k1", "k2", "p1", "p2", "k3")])
    # Ersatzmodell fuer Programme ohne das Schema, aus dem Sichtkegel, den USD selbst berechnet
    win = UsdGeom.Camera(prim).GetCamera(0).frustum.GetWindow()
    (x0, y0), (x1, y1) = win.GetMin(), win.GetMax()
    cal, (T, f, c, k1), S = load_json(EXTRACT / "calibration.json"), load_camera(), Scans()
    Kr, P, Dr = np.array(cal["K_raw"]), np.array(cal["K_rectified"]), np.array(cal["distortion"])
    lid = UsdGeom.Xformable(stage.GetPrimAtPath("/World/EgoRig/rslidar"))
    E, E2, n = [], [], 0
    for i in range(0, len(S), step):
        Mc, Ml = (np.array(x.ComputeLocalToWorldTransform(i * CODES_PER_SCAN)).T for x in (UsdGeom.Xformable(prim), lid))
        p = S[i][0][::20].astype(float)
        q = apply(T, p)                                                        # Kalibrierkette: Punkt -> entzerrtes Bild -> Rohbild
        p, q = p[q[:, 2] > 2], q[q[:, 2] > 2]
        n_ = (camera_pixels(q, f, c, k1) - P[[0, 1], 2]) / P[[0, 1], [0, 1]]
        a1 = cv2.projectPoints(np.c_[n_, np.ones(len(n_))], np.zeros(3), np.zeros(3), Kr, Dr)[0][:, 0]
        u = apply(inv(Mc) @ Ml, p) * [1, -1, -1]                               # USD: Prim-Lage plus OpenCV-Schema
        a2 = cv2.projectPoints(u, np.zeros(3), np.zeros(3), K, D)[0][:, 0]
        ok = (a1 > 0).all(1) & (a1 < [w, h]).all(1) & (abs(n_) < [1.0, .65]).all(1)
        E.append(np.linalg.norm(a1 - a2, axis=1)[ok])
        g = u[ok, :2] / u[ok, 2:]
        ideal = np.c_[(g[:, 0] - x0) / (x1 - x0) * w, (g[:, 1] + y1) / (y1 - y0) * h]
        E2.append(abs(ideal - (g * [K[0, 0], K[1, 1]] + K[:2, 2])).max(1))
        n += ok.sum()
    E, E2 = np.concatenate(E), np.concatenate(E2)
    print(f"\nKamera: {n} echte LiDAR-Punkte ins Rohbild projiziert, USD gegen Kalibrierkette: Median {np.median(E):.3f} px, groesste Abweichung {E.max():.2f} px")
    print(f"   Ersatz-Lochkamera (Brennweite/Apertur) gegen OpenCV-Modell ohne Verzeichnung: hoechstens {E2.max():.2f} px")


def lidar(stage, parts, step=25, sub=6):
    """Dieselben Strahlen wie im echten Scan in die USD schiessen und Entfernungen vergleichen."""
    V, F, own, k = [], [], [], 0
    names = sorted({q["label"] or "-" for q in parts})
    for q in parts:
        V.append(q["p"]), F.append(q["f"] + k), own.append(np.full(len(q["f"]), names.index(q["label"] or "-")))
        k += len(q["p"])
    V, F, own = np.concatenate(V), np.concatenate(F), np.concatenate(own)
    sc = embreex.rtcore_scene.EmbreeScene()
    embreex.mesh_construction.TriangleMesh(sc, V.astype("f4"), F.astype("i4"))
    s, S = np.load(SLAM / "trajectory.npz"), Scans()
    traj, X = Trajectory(s["t"], s["T"]), s["T_ins_lidar"]
    pl = pv.PolyData(V.astype("f4"), np.c_[np.full(len(F), 3), F].ravel())
    D, L, R, S2, N2 = [], [], [], [], []
    rng = np.random.default_rng(0)
    for i in range(0, len(S), step):
        p, _, t = S[i]
        ref = S.stamp[i] + 0.043
        # Sensorpose kommt aus der USD (Zeitcode 6*i), nicht aus den Zwischendaten
        M = np.array(UsdGeom.Xformable(stage.GetPrimAtPath("/World/EgoRig/rslidar")).ComputeLocalToWorldTransform(i * CODES_PER_SCAN)).T
        q = apply(inv(X), deskew(p, t, traj, X, ref))[::sub]
        r = np.linalg.norm(q, axis=1)
        ok = (r > 2) & (r < 80)
        d = (q[ok] / r[ok][:, None]) @ M[:3, :3].T
        o = np.repeat(M[:3, 3][None], len(d), 0)
        h = sc.run(o.astype("f4"), d.astype("f4"), query="INTERSECT", output=True)
        hit = h["primID"] >= 0
        D.append(np.where(hit, h["tfar"] - r[ok], np.inf)), R.append(r[ok])
        L.append(np.where(hit, own[np.maximum(h["primID"], 0)], -1))
        # Abstand echter Messpunkte zur naechsten USD-Flaeche (Stichprobe)
        k = rng.permutation(len(d))[:1200]
        w = o[k] + d[k] * r[ok][k][:, None]
        cell, c = pl.find_closest_cell(w, return_closest_point=True)
        S2.append(np.c_[np.linalg.norm(c - w, axis=1), r[ok][k]]), N2.append(own[cell])
    D, L, R, S2, N2 = map(np.concatenate, (D, L, R, S2, N2))
    print(f"\nVergleich mit {len(range(0, len(S), step))} echten Scans")
    print("A) Abstand echter LiDAR-Punkte zur USD-Oberflaeche")
    for name, m in (("bis 30 m", S2[:, 1] < 30), ("bis 80 m", S2[:, 1] < 80)):
        e = S2[m, 0]
        print(f"   {name}: Median {np.median(e) * 100:.1f} cm, 90 % unter {np.percentile(e, 90) * 100:.0f} cm, innerhalb 10 cm: {np.mean(e < .1) * 100:.0f} %")
    for j, n in enumerate(names):
        e = S2[(N2 == j) & (S2[:, 1] < 30), 0]
        if len(e) > 60:
            print(f"      {n:13} n={len(e):6d}  Median {np.median(e) * 100:5.1f} cm  90 % < {np.percentile(e, 90) * 100:5.1f} cm")
    near = R < 30
    for limit in (.05, .10, .20):
        print(f"   Strahlfehler < {limit:.2f} m (bis 30 m): {np.mean(abs(D[near]) < limit)*100:.2f} %")
    tol = 0.3 + 0.02 * R
    print(f"B) Strahlen (bis 30 m, n={near.sum()}): stimmig {np.mean(abs(D[near]) < tol[near]) * 100:.1f} %, "
          f"USD versperrt freie Sicht {np.mean(D[near] < -tol[near]) * 100:.1f} %, Geometrie fehlt {np.mean(D[near] > tol[near]) * 100:.1f} %")
    f = (D < -tol) & near
    print("   versperrt durch: " + ", ".join(f"{names[j]} {np.sum(f & (L == j)) / near.sum() * 100:.1f} %" for j in np.argsort([-np.sum(f & (L == j)) for j in range(len(names))])[:6]))


if __name__ == "__main__":
    stage, parts = load(SCENE)
    structure(stage)
    drivable(stage)
    camera(stage)
    lidar(stage, parts)
