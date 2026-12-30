"""Schritt 4e: Autos aus den LiDAR-Rohpunkten formen und mit Fotos belegen.

1. Alle Rohpunkte je Auto sammeln, dazu die Strahlen, die am Auto vorbeigehen (sie begrenzen den Umriss).
2. Je Auto ein Distanzfeld fuellen (car_shape.py). Vorgabe fuer Ungesehenes ist ein einfaches Auto aus Schritt 4c.
3. Symmetrieebene suchen: Sie legt Breite und Richtung fest und ergaenzt die abgewandte Seite.
4. Raeder in LiDAR-Daten und Fotos suchen (car_wheels.py), Radkaesten ausschneiden.
5. Textur aus den besten Fotos mischen (car_photo.py).

Jeder 25. Scan bleibt aussen vor. 6_check.py misst genau mit diesen Scans.
Ausgabe: 4_geometry/cars.json (Lage, Masse, Raeder, Kennwerte), 4_geometry/cars.npz (Netze), 4_geometry/textures/auto_XX.jpg
"""
import time
from concurrent.futures import ProcessPoolExecutor

import car_wheels
from car_photo import *

WORKERS = int(os.environ.get("WORKERS", 5))
MIN_RANGE, MAX_RANGE = 3.0, 45.0        # m; naeher als 3 m misst der LiDAR rund 10 cm zu weit
MIN_POINTS = 2000               # darunter bleibt das Auto beim einfachen Modell
MAX_HITS, MAX_FREE = 1_500_000, 200_000
WELL = 0.26                     # m, Tiefe des Radkastens
_photos = None


def photos():
    """Ein Bildzugriff je Prozess."""
    global _photos
    if _photos is None:
        cv2.setNumThreads(2)
        _photos = Photos(float(np.load(GEOM / "ground.npz")["z_ref"]))
    return _photos


# --------------------------------------------------------------------------- Messungen sammeln
def collect(job):
    """Treffer im Umfeld jedes Autos und Strahlen, die durch seinen Quader gehen und erst dahinter enden."""
    first, last, cars, z_ref = job
    s, S = np.load(SLAM / "trajectory.npz"), Scans()
    traj, X = Trajectory(s["t"], s["T"]), s["T_ins_lidar"]
    hits, free = [[] for _ in cars], [[] for _ in cars]
    rng = np.random.default_rng(first)
    for i in range(first, last):
        if i % 25 == 0:
            continue
        p, _, t = S[i]
        ref = S.stamp[i] + 0.043
        T = traj(ref)[0]
        q = apply(T, deskew(p, t, traj, X, ref)) - [0, 0, z_ref]
        o = (T @ X)[:3, 3] - [0, 0, z_ref]
        for k, c in enumerate(cars):
            if np.hypot(o[0] - c["x"], o[1] - c["y"]) > MAX_RANGE:
                continue
            R, m = frame(c)
            a, b = (q - m) @ R, (o - m) @ R
            hi = np.r_[half(c) + [PAD_X, PAD], max(c["height"], LOW) + UP]
            lo = np.r_[-hi[:2], -0.15]
            d = np.where(abs(a - b) < 1e-9, 1e-9, a - b)
            t0, t1 = (lo - b) / d, (hi - b) / d
            near, far = np.minimum(t0, t1).max(1), np.maximum(t0, t1).min(1)
            far_enough = np.linalg.norm(a - b, axis=1) > MIN_RANGE
            for out, sel in ((hits, ((a > lo) & (a < hi)).all(1) & far_enough), (free, (near < far) & (far < 1) & (near > 0))):
                if sel.any():
                    out[k].append(np.c_[a[sel], np.tile(b, (sel.sum(), 1)), np.full(sel.sum(), i)].astype("f4"))

    def pack(v, cap):                                     # Obergrenze je Abschnitt haelt lange Aufnahmen im Speicher
        v = np.concatenate(v) if v else np.zeros((0, 7), "f4")
        return v if len(v) <= cap else v[rng.permutation(len(v))[:cap]]
    return [pack(v, 60000) for v in hits], [pack(v, 20000) for v in free]


def on_ground(c, g):
    """Auto auf den Boden stellen: Hoehe und Neigung aus dem Bodenmodell."""
    a, H = c["yaw"], half(c)
    x, y = np.meshgrid(np.linspace(-H[0], H[0], 9), np.linspace(-H[1], H[1], 5))
    q = np.c_[x.ravel(), y.ravel()]
    w = q @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [c["x"], c["y"]]
    i = [w[:, k] / float(g["cell"]) - g["lo"][k] - .5 for k in (0, 1)]
    z = ndimage.map_coordinates(g["z"], i, order=1, mode="nearest")
    s = np.linalg.lstsq(np.c_[q, np.ones(len(q))], z, rcond=None)[0]
    if not np.isfinite(s).all() or abs(s[:2]).max() > .15:
        s = np.array([0, 0, c["z"]])
    up = unit(np.array([-s[0], -s[1], 1.]))
    ahead = unit(np.array([1., 0, s[0]]))
    R = Rotation.from_rotvec([0, 0, a]).as_matrix() @ np.stack([ahead, np.cross(up, ahead), up], 1)
    return dict(c, z=float(s[2]), rot=R.tolist())


# --------------------------------------------------------------------------- ein Auto
def fill(c, q, o, s, free, wells=(), mirror=False):
    """Distanzfeld eines Autos aus Treffern q, Sensororten o und Scannummern s. Rueckgabe: Feld, Punktzahl, Blockkorrektur (m).

    Ohne mirror nur ein grober Durchgang mit weniger Strahlen, er dient der Suche nach der Symmetrieebene.
    """
    rays = MAX_FREE if mirror else MAX_FREE // 3
    fld = Field(c)
    d = fld.look(fld.prior, q)
    good = (q[:, 2] > .10) & (d < .22) & (d > np.where(q[:, 2] > .62 * c["height"], -.10, -.25))       # tiefer: Innenraum hinter Glas
    for w, depth in wells:
        good &= ~((np.hypot(q[:, 0] - w["x"], q[:, 2] - w["z"]) < w["r"] + .015) & (q[:, 1] * w["side"] > depth))
    n = int(good.sum())
    if n < MIN_POINTS:
        return None, n, 0.
    rng = np.random.default_rng(0)
    pick = lambda k, m: k if len(k) <= m else k[rng.permutation(len(k))[:m]]
    inner = pick(np.flatnonzero((q[:, 2] > .5 * c["height"]) & (d < -.15)), rays // 2)               # Treffer im Innenraum
    k = pick(np.flatnonzero(good), MAX_HITS if mirror else MAX_HITS // 4)
    some = pick(k, rays)
    fld.share = len(some) / len(k)                        # carve sieht nur einen Teil der Treffer
    free = free[:rays]                                   # schon zufaellig geordnet
    fld.carve([(free[:, :3], free[:, 3:6], 0.), (q[some], o[some], TRUNC), (q[inner], o[inner], 0.)])
    q, o, block = q[k], o[k], s[k] // 10
    fld.count_scans(q, s[k])
    for scale in (.10, .05):
        fld.fuse(q, o, scale)
        fld.solve()
    if not mirror:
        return fld, n, 0.
    fld.mirror()
    fld.solve()
    for scale in (.03, .025):
        q1, o1 = fld.align(q, o, block)
        fld.fuse(q1, o1, scale)
        fld.solve()
    fld.calm()
    i = np.unique(block, return_inverse=True)[1]
    move = np.linalg.norm([np.bincount(i, (q1 - q)[:, a]) / np.bincount(i) for a in range(3)], axis=0)
    return fld, n, float(np.median(move))


def turned(a, dx, dy, phi):
    """Punkte und Sensororte in einen verschobenen und gedrehten Rahmen bringen."""
    R = Rotation.from_rotvec([0, 0, phi]).as_matrix()
    a = a.copy()
    for k in (0, 3):
        a[:, k:k + 3] = (a[:, k:k + 3] - [dx, dy, 0]) @ R
    return a


def shape(job):
    """Form, Lage und Raeder eines Autos."""
    k, c, A, B = job
    rng = np.random.default_rng(0)
    A, B = A.astype("f8"), B.astype("f8")
    B = B[rng.permutation(len(B))[:MAX_FREE]]
    info = dict(points=0, source="model", measured=0., mirrored=0., block_shift_cm=0., turn_deg=0., shift_cm=0.)
    c = roofline(c, A[:, :3])
    fld, n, _ = fill(c, A[:, :3], A[:, 3:6], A[:, 6].astype(int), B)
    if fld is not None:
        phi, y0, width, weight = fld.symmetry()
        info.update(turn_deg=np.degrees(phi), shift_cm=100 * y0, symmetry_cells=weight)
        c = dict(moved(c, dy=y0, turn=phi), width=width, width_from="symmetry" if weight else c["width_from"])
        A, B = turned(A, 0, y0, phi), turned(B, 0, y0, phi)
    ws = car_wheels.find(c, A[:, :3], A[:, 3:6], B[:, :3], B[:, 3:6], photos())
    c, ws, dx = car_wheels.fix_length(c, ws, A[:, :3], A[:, 3:6])
    if dx:
        A, B = turned(A, dx, 0, 0), turned(B, dx, 0, 0)
        c = roofline(c, A[:, :3])
    wells = [(w, c["width"] / 2 - WELL) for w in ws]
    if fld is not None:
        fld, n, move = fill(c, A[:, :3], A[:, 3:6], A[:, 6].astype(int), B, wells, mirror=True)
    info["points"] = n
    if fld is None:                                       # zu wenige Punkte: einfaches Auto, aber mit Radkaesten
        fld = Field(c)
        fld.glass = fld.evidence = np.zeros(int(fld.n.prod()))
        fld.measured = np.zeros(fld.n, bool)
    else:
        info.update(source="scan", block_shift_cm=100 * move)
    p, f, glass = fld.panes(*fld.surface(wells))
    mid = p[f].mean(1)
    area = np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1)
    seen = fld.look(ndimage.maximum_filter(fld.measured.astype("f4"), 3), mid) > .3
    other = fld.look(ndimage.maximum_filter(fld.measured.astype("f4"), 3), mid * [1, -1, 1]) > .3
    info.update(measured=float(area[seen].sum() / area.sum()), mirrored=float(area[~seen & other].sum() / area.sum()))
    return k, c, ws, p, f, glass, info


def paint(job):
    """Textur eines Autos. Andere Autos koennen es verdecken, deshalb braucht jeder Aufruf alle Formen."""
    k, shapes = job
    sc = EmbreeScene()
    for _, c, ws, p, f, *_ in shapes:
        R, t = frame(c)
        TriangleMesh(sc, (p @ R.T + t).astype("f4"), f.astype("i4"))
        for w in ws:
            q, g = disc(w)
            TriangleMesh(sc, (q @ R.T + t).astype("f4"), g.astype("i4"))
    _, c, ws, p, f, pane, _ = shapes[k]
    return photos().texture(c, p, f, pane, ws, sc)


def disc(w, n=40):
    """Aussenflaeche eines Rads als Kreisscheibe."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    q = np.c_[w["x"] + w["r"] * np.cos(a), np.full(n, w["side"] * w["face"]), w["z"] + w["r"] * np.sin(a)]
    i = np.arange(n)
    f = np.c_[np.full(n, n), i, (i + 1) % n]
    return np.r_[q, [[w["x"], w["side"] * w["face"], w["z"]]]], f[:, ::-1] if w["side"] > 0 else f


def main():
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.1f} s] {s}", flush=True)
    g = np.load(GEOM / "ground.npz")
    cars = [on_ground(c, g) for c in load_json(GEOM / "objects.json")["cars"]]
    (GEOM / "textures").mkdir(exist_ok=True)
    for x in (GEOM / "textures").glob("auto_*.jpg"):
        x.unlink()
    n = len(Scans())
    e = np.unique(np.r_[np.arange(0, n, 40), n])
    data, table = {}, []
    with ProcessPoolExecutor(WORKERS) as ex:
        r = list(ex.map(collect, [(a, b, cars, float(g["z_ref"])) for a, b in zip(e[:-1], e[1:])]))
        hits = [np.concatenate([x[0][k] for x in r]) for k in range(len(cars))]
        free = [np.concatenate([x[1][k] for x in r]) for k in range(len(cars))]
        del r
        log(f"{sum(map(len, hits)) / 1e6:.1f} Mio Treffer und {sum(map(len, free)) / 1e6:.1f} Mio vorbeigehende Strahlen an {len(cars)} Autos")
        order = np.argsort([-len(h) for h in hits])
        shapes = sorted(ex.map(shape, ((int(k), cars[k], hits[k], free[k]) for k in order)), key=lambda x: x[0])
        log("Formen fertig")
        for (k, c, ws, p, f, glass, info), t in zip(shapes, ex.map(paint, ((k, shapes) for k in range(len(cars))))):
            name = f"auto_{k:02d}.jpg"
            uv, kind, discs, colour, views = np.zeros((len(f), 3, 2)), np.zeros(len(f), "u1"), [], c["rgb"], []
            if t is not None:
                image, uv, kind, discs, bgr, views = t
                h, w = image.shape[:2]
                assert cv2.imwrite(str(GEOM / "textures" / name), image.clip(0, 255).astype("u1"), [cv2.IMWRITE_JPEG_QUALITY, 92])
                uv = np.stack([(uv[..., 0] + .5) / w, 1 - (uv[..., 1] + .5) / h], -1)
                colour = [float(v) for v in bgr[::-1]]
                for v, d in zip(ws, discs):
                    v["photo"] = [d["kind"], (d["col"] + .5) / w, 1 - (d["row"] + .5) / h, d["size"] / w, d["size"] / h]
            area = np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1)
            info.update(photo=float(area[kind == 1].sum() / area.sum()), photo_mirrored=float(area[kind == 2].sum() / area.sum()), views=views)
            data.update({f"p{k}": p.astype("f4"), f"f{k}": f.astype("i4"), f"n{k}": vertex_normals(p, f).astype("f4"),
                         f"glass{k}": glass, f"uv{k}": uv.astype("f4"), f"kind{k}": kind})
            table.append(dict(c, rgb=colour, wheels=ws, texture=name if t is not None else None, **info))
            log(f"Auto {k:02d}: {info['source']:5} {info['points']:7d} Punkte, {c['length']:.2f} x {c['width']:.2f} m, gemessen {info['measured']:4.0%}, "
                f"gespiegelt {info['mirrored']:4.0%} | Foto {info['photo']:4.0%}, gespiegelt {info['photo_mirrored']:4.0%} | "
                f"Raeder {' '.join(w['source'][0] for w in ws)}, Radstand {ws[0]['x'] - ws[2]['x']:.2f} m")
    np.savez_compressed(GEOM / "cars.npz", **data)
    save_json(GEOM / "cars.json", table)


if __name__ == "__main__":
    main()
