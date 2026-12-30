"""Schritt 4c: Objekte aus der Karte - Autos, Baeume, Masten, Mauern/Findlinge, Reststrukturen.

Alles hier ist gemessen, Annahmen sind im Datensatz vermerkt (z. B. "length_from": "assumed").
Ausgabe: 4_geometry/objects.json (Parameter) und objects.npz (Netze, Laubflaechen, Surfel).
Hoehen sind absolut im USD-Rahmen (z = 0 am Startpunkt).
"""
import functools
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree
from sklearn.cluster import DBSCAN

from common import *
from views import Views

t0 = time.time()
log = lambda s: print(f"[{time.time() - t0:5.1f} s] {s}", flush=True)


# --------------------------------------------------------------------------- Karte laden
def load():
    m, g = np.load(CLEAN / "map.npz"), np.load(GEOM / "ground.npz")
    p = m["p"] - np.array([0, 0, float(g["z_ref"])], "f4")
    z, lo, cell = g["z"], g["lo"], float(g["cell"])

    def ground(xy):
        xy = np.asarray(xy)
        c = [np.atleast_2d(xy)[:, k] / cell - lo[k] - .5 for k in (0, 1)]
        r = ndimage.map_coordinates(z, c, order=1, mode="nearest")
        return r if xy.ndim > 1 else float(r[0])

    return p, m["cls"], m["rgb"], m["has_rgb"], m["conf"], ground, m["n"]


def facade_dist(xy, F):
    """Abstand im Grundriss zur naechsten Fassade."""
    d = np.full(len(xy), 1e3, "f4")
    for f in F:
        a, b = np.array(f["a"]), np.array(f["b"])
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        r = xy - a
        t = np.clip(r @ u, 0, L)
        d = np.minimum(d, np.hypot(*(r - t[:, None] * u).T))
    return d


# --------------------------------------------------------------------------- Autos
ROOF = np.array([(0, .60), (.012, .74), (.03, .86), (.07, .945), (.14, .985), (.25, 1), (.45, 1), (.58, .96), (.66, .86),
                 (.74, .70), (.80, .655), (.93, .60), (.985, .52), (1, .42)])       # Heck -> Front, Anteil der Hoehe


def face(v, edge, inward, reach=0.30):
    """Lage einer Flaeche: dichteste Stelle nahe der Aussenkante statt der aeussersten (verrauschten) Punkte."""
    d = (v - edge) * inward                                # Tiefe hinter der Kante
    d = d[(d > -0.05) & (d < reach)]
    if len(d) < 25:
        return edge + inward * 0.03
    hst, e = np.histogram(d, np.arange(-0.05, reach + .02, .02))
    hst = ndimage.gaussian_filter1d(hst.astype(float), 1.0)
    first = np.argmax(hst > 0.6 * hst.max())               # erste deutliche Haeufung von aussen
    k = first + np.argmax(hst[first:first + 4])
    return edge + inward * (e[k] + .01)


def fit_box(body, yaw_site):
    """Rechteck im Grundriss, dessen Kanten den Punkten am naechsten liegen; x-Achse = Laengsachse."""
    best = None
    for yaw in np.r_[yaw_site + np.radians(np.arange(-12, 12.1, 1)), yaw_site + np.pi / 2 + np.radians(np.arange(-12, 12.1, 1))]:
        R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        w = body @ R.T
        lo, hi = np.percentile(w, 1, 0), np.percentile(w, 99, 0)
        d = np.minimum(np.minimum(abs(w - lo), abs(w - hi)).min(1), 0.3)
        ext = hi - lo
        s = d.mean() + (0.05 if ext[0] < ext[1] else 0)       # x-Achse = Laengsachse
        if best is None or s < best[0]:
            best = (s, yaw, R, lo, hi)
    return best[1:]


def fit_bus(q, h, rgb, has, yaw_site):
    """Bus: Quader mit gemessener Laenge, Breite und Hoehe (Scheiben sind fuer den LiDAR durchsichtig)."""
    low = (h > 0.4) & (h < 1.3)
    if low.sum() < 200:
        return None
    yaw, R, lo, hi = fit_box(q[low, :2], yaw_site)
    w = q[low, :2] @ R.T
    for a in (0, 1):
        lo[a], hi[a] = face(w[:, a], lo[a], 1), face(w[:, a], hi[a], -1)
    L, Wd = hi - lo
    H = float(np.percentile(h, 99))
    if not (8 < L < 19 and 2.0 < Wd < 3.2 and 2.4 < H < 4.2):
        return None
    c = np.linalg.inv(R) @ ((lo + hi) / 2)
    pick = lambda s: (np.median(rgb[s & has], 0) if (s & has).sum() > 20 else np.array([200, 205, 210])).tolist()
    return dict(x=float(c[0]), y=float(c[1]), yaw=float(yaw), length=float(L), width=float(Wd), height=H,
                rgb=pick(low), rgb_roof=pick(h > H - .4), n_voxels=int(len(q)))


def fit_car(q, h, rgb, has, yaw_site, traj):
    """Orientiertes Rechteck an die Karosserie, Dachlinie aus den Punkten."""
    body = q[(h > 0.3) & (h < 1.0), :2]
    if len(body) < 40:
        return None
    yaw, R, lo, hi = fit_box(body, yaw_site)
    # Kanten auf die Karosserieflaechen setzen (Spiegel und Rauschen liegen weiter aussen)
    w = q[(h > 0.40) & (h < 0.85), :2] @ R.T
    for a in (0, 1):
        o = w[:, 1 - a]
        m, half = (lo + hi)[1 - a] / 2, (hi - lo)[1 - a] / 2
        v = w[abs(o - m) < .7 * half, a]
        lo[a], hi[a] = face(v, lo[a], 1), face(v, hi[a], -1)
    ext = hi - lo
    if ext[0] < 1.4 or ext[1] > 2.6 or ext[0] > 6.5:
        return None
    # Seite, von der aus gemessen wurde
    v = traj @ R.T
    near = np.argmin(np.linalg.norm(v - (lo + hi) / 2, axis=1))
    toward = np.sign(v[max(near - 20, 0):near + 20].mean(0) - (lo + hi) / 2)
    src = {}
    for k, (name, full, typ) in enumerate((("length", 3.5, 4.4), ("width", 1.55, 1.82))):
        src[name] = "measured"
        if ext[k] < full:
            src[name] = "assumed"
            if toward[k] > 0:
                lo[k] = hi[k] - typ
            else:
                hi[k] = lo[k] + typ
    L, Wd = hi - lo
    c = (lo + hi) / 2
    w = np.c_[q[:, :2] @ R.T - c, h]
    mid = abs(w[:, 1]) < 0.38 * Wd
    H = float(np.clip(np.percentile(w[mid, 2], 96) if mid.sum() > 30 else 1.48, 1.25, 2.7))
    # gemessene Dachlinie in 10-cm-Schritten
    n = int(round(L / 0.1)) + 1
    s = np.linspace(0, 1, n)
    k = np.clip(((w[:, 0] / L + .5) * (n - 1)).round().astype(int), 0, n - 1)
    prof = np.full(n, np.nan)
    for i in range(n):
        a = mid & (k == i)
        if a.sum() >= 4:
            prof[i] = np.percentile(w[a, 2], 88)
    # Fahrtrichtung: Passt die Schablone vorwaerts oder rueckwaerts besser?
    tf = np.interp(s, ROOF[:, 0], ROOF[:, 1]) * H
    ok = np.isfinite(prof) & (prof > 0.45)
    ef, eb = (np.abs(prof[ok] - x[ok]).mean() if ok.any() else 0 for x in (tf, tf[::-1]))
    if eb < ef:                                               # Front zeigt nach -x: drehen
        yaw += np.pi
        prof, ok = prof[::-1], ok[::-1]
    # Schablone an die Messung anheften; unter der Haube sind nur Messwerte nahe der Schablone glaubhaft
    use = ok & (abs(prof - tf) < 0.40)
    off = np.interp(s, s[use], (prof - tf)[use]) if use.sum() > 3 else np.zeros(n)
    roof = np.minimum(ndimage.gaussian_filter1d(tf + off, 0.7), H)
    bc = has & (w[:, 2] > 0.4) & (w[:, 2] < 0.62 * H) & (abs(w[:, 1]) > 0.3 * Wd)
    col = np.median(rgb[bc if bc.sum() > 20 else has], 0) if has.any() else np.array([120, 120, 125])
    ctr = np.linalg.inv(R) @ c
    return dict(x=float(ctr[0]), y=float(ctr[1]), yaw=float((yaw + np.pi) % (2 * np.pi) - np.pi), length=float(L), width=float(Wd),
                height=H, roof=roof.tolist(), rgb=col.tolist(), length_from=src["length"], width_from=src["width"],
                roof_measured=float(use.mean()), heading_margin=float(abs(ef - eb)), n_voxels=int(len(q)))


# --------------------------------------------------------------------------- Staemme und Masten
def stems(p, h, cls):
    """Schmale senkrechte Saeulen: im 10-cm-Raster zwischen 0,6 und 2,0 m fast durchgehend belegt.

    Rueckgabe: Achsen der Saeulen und Fussabdruecke flacher Tafeln (Infostele, Schild), jeweils im Grundriss.
    """
    s = (h > 0.6) & (h < 2.0)
    q, hh, post = p[s], h[s], np.isin(cls[s], [5, 6, 7])
    c = np.floor(q[:, :2] / 0.1).astype(int)
    lo = c.min(0)
    c -= lo
    shp = c.max(0) + 2
    key = np.unique(np.ravel_multi_index((c[:, 0], c[:, 1], ((hh - .6) / .1).astype(int)), (*shp, 15)))
    occ = np.bincount(key // 15, minlength=shp[0] * shp[1]).reshape(shp)
    solid = ndimage.uniform_filter(occ.astype(float), 3) * 9 >= 9
    lab, n = ndimage.label(solid, np.ones((3, 3)))
    sm = ndimage.gaussian_filter(occ.astype(float), 1.0)
    peak = solid & (sm == ndimage.maximum_filter(sm, 5))                  # lokale Maxima, Umkreis 20 cm
    k = np.ravel_multi_index((c[:, 0], c[:, 1]), shp)
    a, b = (ndimage.uniform_filter(np.bincount(k, w, shp[0] * shp[1]).reshape(shp), 3) for w in (post, None))
    out, plates = [], []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        ext = np.array([x.stop - x.start for x in sl]) * 0.1
        if ext.max() > 6:
            continue
        o = [x.start for x in sl]
        ij = np.argwhere(lab[sl] == i) + o
        pk = np.argwhere(peak[sl] & (lab[sl] == i)) + o
        pk = pk[np.argsort(-sm[pk[:, 0], pk[:, 1]])]
        far = []                                                          # Maxima mit mindestens 35 cm Abstand
        for v in pk:
            if all(np.hypot(*(v - w)) >= 3.5 for w in far) and sm[tuple(v)] > .4 * sm[tuple(pk[0])]:
                far.append(v)
        mast = [v for v in far if a[tuple(v)] > .5 * b[tuple(v)]]         # Bildklasse Mast/Schild
        xy = lambda v: (np.asarray(v, float) + lo + .5) * 0.1
        if .6 <= ext.max() <= 2.0 and len(mast) < 2:                      # flach und breit: Tafel?
            w = xy(ij)
            _, E = np.linalg.eigh(np.cov((w - w.mean(0)).T))
            e = np.ptp((w - w.mean(0)) @ E, axis=0) + .1
            if e[1] > .8 and e[0] < .55 and e[1] > 2 * e[0]:
                plates.append(w)
                continue
        if ext.max() <= 1.0:
            out += [xy(v) for v in far] if len(far) > 1 else [xy(ij.mean(0))]
        else:                                                             # Mast dicht an etwas anderem
            out += [xy(v) for v in mast]
    return np.array(out), plates


def around(tree, xy, r):
    """Indizes aller Punkte im Umkreis r um mindestens eine der Positionen."""
    return np.unique(np.concatenate([np.asarray(v, int) for v in tree.query_ball_point(xy, r)]))


def panel(w, p, h, cls, rgb, has, ground):
    """Tafel als Quader: Richtung, Breite, Dicke und Hoehe aus den Punkten."""
    if len(p) < 300 or np.isin(cls, [13, 14, 15]).mean() > .3:
        return None
    c = p[:, :2].mean(0)
    _, E = np.linalg.eigh(np.cov((p[:, :2] - c).T))
    q = (p[:, :2] - c) @ E
    lo, hi = np.percentile(q, 2, 0), np.percentile(q, 98, 0)
    bins = np.unique((h / .25).astype(int))
    gap = np.where(np.diff(bins) > 2)[0]
    top = float((bins[gap[0]] if len(gap) else bins[-1]) * .25 + .25)
    t0, t1 = face(q[:, 0], lo[0], 1, .15), face(q[:, 0], hi[0], -1, .15)
    if top < 1.8 or hi[1] - lo[1] < .5:
        return None
    m = c + E @ [(t0 + t1) / 2, (lo[1] + hi[1]) / 2]
    f = has & (h > .5)
    return dict(x=float(m[0]), y=float(m[1]), z=float(ground(m)), yaw=float(np.arctan2(E[1, 1], E[0, 1])), length=float(hi[1] - lo[1] - .04),
                thickness=float(max(t1 - t0, .06)), height=float(min(top, np.percentile(h, 99.5))), cls=7, label="sign", thickness_from="measured",
                rgb=np.percentile(rgb[f], 70, axis=0).tolist() if f.any() else [200, 200, 200])


def circle(q):
    A = np.c_[2 * q, np.ones(len(q))]
    s = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)[0]
    return s[:2], np.sqrt(max(s[2] + s[:2] @ s[:2], 1e-4))


R_GRID, O_GRID = np.arange(.02, .42, .005), np.arange(-.15, .151, .01)
views = functools.lru_cache(1)(Views)


def edge_score(args):
    """Fuer ein Foto: Wie gut passen zwei Kanten im Abstand 2r um die (seitlich verschobene) Achse?"""
    k, items, z_ref = args
    cv2.setNumThreads(1)
    V = views()
    im = cv2.GaussianBlur(cv2.imread(str(EXTRACT / "images" / V.items[k]["file"])).astype(np.float32), (0, 0), 1.0)
    gx, xs = (np.roll(im, -1, 1) - np.roll(im, 1, 1)) / 2, np.arange(im.shape[1])
    cam, out = V.T[k][:2, 3], []
    for j, x, y, z, h0, h1 in items:
        q = np.c_[np.full(12, x), np.full(12, y), z + z_ref + np.linspace(h0, h1, 12)]
        a = np.array([x, y]) - cam
        n = np.array([-a[1], a[0]]) / np.linalg.norm(a)
        (u, d), (v, _) = V.project(k, q), V.project(k, q + np.r_[n * .1, 0])
        if (d < 2).any() or (u < [80, 5]).any() or (u > [1848, 1190]).any():
            continue
        s = (v[:, 0] - u[:, 0]) / .1                              # Pixel je Meter quer zur Blickrichtung
        S = np.zeros((len(R_GRID), len(O_GRID)))
        for i in range(12):
            row = gx[int(round(u[i, 1]))]
            e = [np.linalg.norm([np.interp((u[i, 0] + s[i] * (O_GRID[None] + sg * R_GRID[:, None])).ravel(), xs, row[:, c])
                                 for c in range(3)], axis=0) for sg in (-1, 1)]
            S += np.minimum(np.minimum(*e), 25).reshape(S.shape) / 12
        out.append((j, S, n))
    return out


def photo_radius(items, z_ref):
    """Radius und Achse von Staemmen/Masten aus den Fotos nachmessen.

    Der LiDAR-Strahl ist mehrere Zentimeter breit und laesst duenne Dinge dicker erscheinen (Laternen +4,5 cm, junge
    Baeume +10 cm). Wo kein Foto reicht, wird der LiDAR-Radius um die an den uebrigen Objekten gemessene Aufweitung korrigiert.
    """
    V = views()
    C, F = V.T[:, :3, 3], V.T[:, :3, 2]
    jobs = {}
    for j, o in enumerate(items):
        d = np.array([o["x"], o["y"]]) - C[:, :2]
        r = np.linalg.norm(d, axis=1)
        a = np.degrees(np.arccos(np.clip((d * F[:, :2]).sum(1) / r / np.linalg.norm(F[:, :2], axis=1), -1, 1)))
        ok = np.where((r > 3) & (r < 25) & (a < 40))[0]
        top = o.get("height", 2.0)
        for k in ok[np.argsort(r[ok])][:10]:
            jobs.setdefault(int(k), []).append((j, o["x"], o["y"], o["z"], min(.6, .3 * top), min(top - .1, 2.4)))
    acc = {}
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 6))) as ex:
        for r in ex.map(edge_score, [(k, v, z_ref) for k, v in jobs.items()]):
            for j, S, n in r:
                acc.setdefault(j, []).append((S, n))
    wide = []
    for j, L in acc.items():
        b = np.mean([S.max(1) for S, _ in L], 0)
        i = int(np.argmax(b))
        q = (b[i] - np.median(b)) / (1.4826 * np.median(abs(b - np.median(b))) + 1e-6)
        rl = items[j]["radius"]                                        # grob erwartet: LiDAR-Radius ohne 12 cm Aufweitung
        low = (.4 if "height" in items[j] else .15) * np.sqrt(max(rl ** 2 - .12 ** 2, .05 ** 2))      # Zweige am Stamm blaehen rl auf
        if len(L) < 2 or b[i] < 7 or q < 3 or not max(low, .022) < R_GRID[i] < rl + .03:
            continue
        A = np.array([n for S, n in L if S[i].max() > 6] + [[.3, 0], [0, .3]])       # Vorwissen: LiDAR-Achse auf wenige cm genau
        o = np.array([O_GRID[int(np.argmax(S[i]))] for S, n in L if S[i].max() > 6] + [0, 0])
        dx = np.linalg.lstsq(A, o, rcond=None)[0]
        if np.linalg.norm(dx) > .12:
            continue
        wide.append(np.sqrt(max(items[j]["radius"] ** 2 - R_GRID[i] ** 2, 0)))
        items[j].update(x=items[j]["x"] + float(dx[0]), y=items[j]["y"] + float(dx[1]), radius_lidar=items[j]["radius"],
                        radius=float(R_GRID[i]), radius_from="photo", axis_shift=float(np.linalg.norm(dx)))
    s = float(np.median(wide)) if wide else 0.12
    for o in items:
        if "radius_from" not in o:
            o.update(radius_lidar=o["radius"], radius=float(np.sqrt(max(o["radius"] ** 2 - s ** 2, .03 ** 2))), radius_from="lidar, corrected")
    return len(wide), s


def cards(p, rgb, size, rng):
    """Je Punkt ein kleines, zufaellig gedrehtes Viereck."""
    n = len(p)
    a = rng.normal(size=(n, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(a, rng.normal(size=(n, 3)))
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    s = (np.broadcast_to(size, n) * rng.uniform(.8, 1.2, n) / 2)[:, None]
    v = np.stack([p - a * s - b * s, p + a * s - b * s, p + a * s + b * s, p - a * s + b * s], 1)
    return v.reshape(-1, 3).astype("f4"), rgb.astype("u1")


def main():
    rng = np.random.default_rng(0)
    p, cls, rgb, has, conf, ground, hits = load()
    F = load_json(GEOM / "buildings.json")
    T = np.load(SLAM / "trajectory.npz")["T"][::25, :2, 3]
    h = p[:, 2] - ground(p[:, :2])
    dist = cKDTree(T).query(p[:, :2], workers=-1)[0]
    d0 = np.subtract(F[0]["b"], F[0]["a"]) if F else np.array([1.,0.])
    yaw_site = float((np.arctan2(d0[1], d0[0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    log(f"{len(p) / 1e6:.1f} Mio Voxel, Ausrichtung des Platzes {np.degrees(yaw_site):.1f} Grad")
    free = np.ones(len(p), bool)                               # noch keinem Objekt zugeordnet
    near_f = np.zeros(len(p), bool)
    b = h > 0.1
    near_f[b] = facade_dist(p[b, :2], F) < 0.6
    free &= b & ~near_f & (h < 30)

    # ---- Busse
    s = np.where(np.isin(cls, [13, 14, 15]) & free & (h > 0.3) & (h < 4.2) & (dist < 70))[0]
    q, _ = voxel_down(p[s], 0.15)
    lab = DBSCAN(eps=0.5, min_samples=8).fit_predict(q)
    d, k = cKDTree(q).query(p[s], workers=-1, distance_upper_bound=0.25)
    lab = np.where(np.isfinite(d), lab[np.minimum(k, len(q) - 1)], -1)
    buses = []
    for k in range(lab.max() + 1):
        i = s[lab == k]
        if len(i) < 3000 or np.ptp(p[i, :2], 0).max() < 7:
            continue
        c = fit_bus(p[i], h[i], rgb[i], has[i], yaw_site)
        if c:
            R = np.array([[np.cos(c["yaw"]), np.sin(c["yaw"])], [-np.sin(c["yaw"]), np.cos(c["yaw"])]])
            w = (p[:, :2] - [c["x"], c["y"]]) @ R.T
            free[(abs(w[:, 0]) < c["length"] / 2 + .3) & (abs(w[:, 1]) < c["width"] / 2 + .3) & (h < c["height"] + .3)] = False
            c["z"] = float(np.median(ground(np.array([c["x"], c["y"]]) + np.array([[x, y] for x in (-4, 0, 4) for y in (-1, 1)]) @ R)))
            buses.append(c)
            print(f"  Bus ({c['x']:.1f},{c['y']:.1f}) {np.degrees(c['yaw']):.1f} Grad  {c['length']:.2f} x {c['width']:.2f} x {c['height']:.2f} m")
    log(f"{len(buses)} Bus(se)")

    # ---- Autos
    s = np.where(np.isin(cls, [13, 14]) & free & (h > 0.25) & (h < 2.8) & (dist < 70))[0]
    lab = DBSCAN(eps=0.35, min_samples=12).fit_predict(p[s])
    low = np.where((h > 0.05) & (h < 3.0) & (dist < 72))[0]
    low_tree = cKDTree(p[low, :2])
    cars = []
    for k in range(lab.max() + 1):
        i = s[lab == k]
        if len(i) < 250:
            continue
        c = fit_car(p[i], h[i], rgb[i], has[i], yaw_site, T)
        if c is None:
            continue
        # angrenzende Voxel (Raeder, Scheiben, Spiegel) gehoeren dazu
        R = np.array([[np.cos(c["yaw"]), np.sin(c["yaw"])], [-np.sin(c["yaw"]), np.cos(c["yaw"])]])
        a = low[low_tree.query_ball_point([c["x"], c["y"]], 3.8)]
        w = (p[a, :2] - [c["x"], c["y"]]) @ R.T
        inside = (abs(w[:, 0]) < c["length"] / 2 + .25) & (abs(w[:, 1]) < c["width"] / 2 + .25) & (h[a] < c["height"] + .25)
        # Pflicht: fast alle Punkte im Quader sind als Fahrzeug klassifiziert (gemessen: Autos ab .88, Fehlkandidaten bis .54)
        t = a[inside & (h[a] > 0.3) & (h[a] < min(c["height"], 2.2))]
        c["class_share"] = float(np.isin(cls[t], [13, 14, 15]).mean())
        if c["class_share"] < 0.75 or c["roof_measured"] < 0.1:
            print(f"  verworfen: ({c['x']:.1f},{c['y']:.1f}) Fahrzeuganteil {c['class_share']:.2f}, Dachlinie {c['roof_measured']:.2f}")
            continue
        free[a[inside]] = False
        c["z"] = float(np.median(ground(np.array([c["x"], c["y"]]) + np.array([[0, 0], [1.3, .7], [1.3, -.7], [-1.3, .7], [-1.3, -.7]]) @ R)))
        cars.append(c)
    # Doppelte (geteilte Cluster) entfernen: der mit mehr Punkten gewinnt
    cars.sort(key=lambda c: -c["n_voxels"])
    keep = []
    for c in cars:
        if all(np.hypot(c["x"] - o["x"], c["y"] - o["y"]) > 2.0 for o in keep):
            keep.append(c)
    cars = keep
    log(f"{len(cars)} Autos")

    # ---- Vegetation: Klassen im 0,5-m-Raster glaetten, weil Laub oft das Gebaeude dahinter als Klasse erbt
    c5 = np.floor(p / 0.5).astype(int)
    lo5 = c5.min(0)
    c5 -= lo5
    shp = c5.max(0) + 1
    fl = np.ravel_multi_index(c5.T, shp)
    u, ui = np.unique(fl[free], return_inverse=True)
    grid_v, grid_a = np.zeros(shp, "f4"), np.zeros(shp, "f4")
    grid_v.flat[u] = np.bincount(ui, (cls[free] == 8).astype(float))
    grid_a.flat[u] = np.bincount(ui)
    fr = ndimage.uniform_filter(grid_v, 3) / np.maximum(ndimage.uniform_filter(grid_a, 3), 1e-6)
    veg = free & (fr.flat[fl] > 0.4) & (h > 0.3)
    del grid_v, grid_a, fr
    log("Vegetation geglaettet")

    # ---- Staemme, Masten, Tafeln. Zweiter Durchgang findet Pfosten, die dicht neben einem schon erkannten stehen
    cKD_T = cKDTree(T)
    trees, poles, panels, taken = [], [], [], np.zeros(len(p), bool)
    share = lambda k, c: float(np.isin(cls[k], c).mean()) if len(k) else 0.0
    for run in range(2):
        st = np.where(free & ~taken)[0]
        C, plates = stems(p[st], h[st], cls[st])
        tree2 = cKDTree(p[st, :2])
        for w in plates:
            a = st[around(tree2, w, .12)]
            a = a[(h[a] > .2) & (h[a] < 6)]
            b_ = panel(w, p[a], h[a], cls[a], rgb[a], has[a], ground)
            if b_:
                panels.append(b_)
                near = st[around(tree2, w, .3)]
                taken[near[h[near] < b_["height"] + .3]] = True
        reach = np.clip(cKDTree(C).query(C, k=2)[0][:, 1] / 2, .2, .45)      # dicht benachbarte Saeulen nicht vermischen
        for ctr, rc in zip(C, reach):
            a = st[tree2.query_ball_point(ctr, 2.6)]
            a = a[~taken[a]]
            r = np.linalg.norm(p[a, :2] - ctr, axis=1)
            core = a[(r < rc) & (h[a] > 0.5) & (h[a] < 2.0)]
            if len(core) < 25 or share(core, [13, 14, 15]) > .5:
                continue
            c, rad = circle(p[core, :2])
            if np.linalg.norm(c - ctr) > min(0.35, rc) or rad > 0.5:
                m = np.median(p[core, :2], 0)
                c, rad = m, np.percentile(np.linalg.norm(p[core, :2] - m, axis=1), 70)
            # hohe Masten: der Teil ueber 2,3 m steht frei, Achse und Radius dort bestimmen
            r = np.linalg.norm(p[a, :2] - c, axis=1)
            hi = a[(r < .7) & (h[a] > 2.3) & (h[a] < 6)]
            if len(hi) > 100 and share(hi, [5, 6, 7]) > .5:
                m = np.median(p[hi, :2], 0)
                hi = hi[np.linalg.norm(p[hi, :2] - m, axis=1) < .35]
                c2, rad2 = circle(p[hi, :2])
                if np.linalg.norm(c2 - m) < .15 and rad2 < .35:
                    c, rad = c2, rad2
            rad = float(np.clip(rad, 0.03, 0.40))
            r = np.linalg.norm(p[a, :2] - c, axis=1)
            inner = a[r < rad + (0.2 if run else 0.12)]
            if not len(inner) or any(np.hypot(c[0] - o["x"], c[1] - o["y"]) < 0.33 for o in trees + poles):
                continue
            cnt = np.bincount((h[inner] / 0.25).astype(int), minlength=8)
            bins = np.where(cnt >= max(1, (.25 if run else .05) * np.median(cnt[2:8])))[0]        # einzelne Streupunkte zaehlen nicht
            gap = np.where(np.diff(bins) > 5)[0]
            top = float((bins[gap[0]] if len(gap) else bins[-1]) * 0.25 + 0.25)
            n_in = ((r < rad + .15) & (h[a] > 2)).sum()
            # Baum oder Mast? Ring 0,4-0,9 m um die Achse: bei Masten fast leer (gemessen: Masten < 0,55, Baeume > 0,6)
            up = h[a] > 2
            ring = ((r > .4) & (r < .9) & up).sum() / max(((r < .3) & up).sum(), 1)
            n_out = ((r > rad + .35) & (r < 2.5) & up).sum()
            it = dict(x=float(c[0]), y=float(c[1]), z=float(ground(c)), radius=rad)
            # Bildklasse entlang der Achse: unten Mast/Schild, oben Laub?
            post = max(share(core[conf[core] > 0], [5, 6, 7]), share(a[(r < .3) & up], [5, 6, 7]) if top > 3.5 else 0)
            leafy = share(a[(r < .3) & up], [8])
            crown = (ring > 0.55 or top < 2.2) and n_out > max(1.5 * n_in, 250) and (veg[a] & up).sum() > 150
            bare = top > 3 and leafy > .7 and post < .15              # kahler Baum: schlank wie ein Mast, aber Klasse Vegetation
            if post < .5 and (crown or bare):
                it["stem_top"] = top
                trees.append(it)
                taken[a[(r < rad + .3) & (h[a] < 2.5)]] = True            # Stamm wird Zylinder, nicht noch einmal Block
            elif top > 0.7 and cKD_T.query(c)[0] < 60:
                poles.append(dict(it, height=top, rgb=np.median(rgb[core[has[core]]], 0).tolist() if has[core].any() else [150, 150, 150]))
                taken[inner[h[inner] < top + .1]] = True
        log(f"Durchgang {run + 1}: {len(trees)} Baeume mit Stamm, {len(poles)} Masten/Poller, {len(panels)} Tafeln")
    # was unmittelbar um einen Mast liegt, ist Messrauschen des Masts
    for o in poles:
        a = st[tree2.query_ball_point([o["x"], o["y"]], o["radius"] + .2)]
        taken[a[h[a] < o["height"] + .3]] = True
    n_photo, widen = photo_radius(trees + poles, float(np.load(GEOM / "ground.npz")["z_ref"]))
    log(f"Durchmesser: {n_photo} aus Fotos gemessen, uebrige um die LiDAR-Aufweitung ({widen * 100:.0f} cm) korrigiert")
    veg &= ~taken

    # ---- Laub: Voxel dem naechsten Stamm zuordnen (max. 4,5 m), Rest sind Straeucher/entfernte Baeume
    i = np.where(veg)[0]
    P, V, G, ok_c = [], [], [], []
    for (r0, r1, vs) in ((0, 25, .14), (25, 50, .21), (50, 200, .34)):
        k = i[(dist[i] >= r0) & (dist[i] < r1)]
        if not len(k):
            continue
        lum = rgb[k].astype(int)
        good = has[k] & (lum.max(1) < 185) & (lum.max(1) > 25) & (lum[:, 2] < lum[:, 1] + 12)   # kein Himmel, kein Schwarz
        w = good + 1e-6
        q, cr, cg, cb, cw, n = voxel_down(p[k], vs, *(rgb[k, j] * w for j in range(3)), w)
        P.append(q)
        V.append(np.stack([cr, cg, cb], 1) / cw[:, None])
        G.append(np.full(len(q), vs * 0.95))
        ok_c.append(cw / n > 0.05)
    P, V, G, ok_c = map(np.concatenate, (P, V, G, ok_c))
    _, nb = cKDTree(P[ok_c]).query(P[~ok_c], k=8, workers=-1)
    V[~ok_c] = V[ok_c][nb[np.arange(len(nb)), rng.integers(0, 8, len(nb))]]
    log(f"Laubfarben: {ok_c.mean() * 100:.0f} % direkt aus Bildern")
    xy = np.array([[t["x"], t["y"]] for t in trees]).reshape(-1,2)
    d, own = cKDTree(xy).query(P[:, :2])
    own = np.where(d < 4.5, own, -1)
    gone = own < 0
    lab = np.full(len(P), -1)
    if gone.any():
        lab[gone] = DBSCAN(eps=0.8, min_samples=6).fit_predict(P[gone])
    ok = (own >= 0) | (lab >= 0)
    group = np.where(own >= 0, own, len(trees) + lab)
    for t, tr in enumerate(trees):
        q = P[group == t]
        rr = np.linalg.norm(q[:, :2] - [tr["x"], tr["y"]], axis=1)
        crown = q[rr > tr["radius"] + .45]
        hh = crown[:, 2] - tr["z"] if len(crown) else np.array([2.0])
        tr["crown_base"], tr["top"] = float(np.percentile(hh, 5)), float(np.percentile(q[:, 2] - tr["z"], 99.5)) if len(q) else 2.0
        if len(crown) < 60 and tr["stem_top"] > 3:                    # kahl: Stamm bis zur gemessenen Hoehe
            tr["crown_base"], tr["top"] = .6 * tr["stem_top"], tr["stem_top"]
        tr["crown_radius"] = float(np.percentile(rr, 95)) if len(q) else 0.0
    lv, lc = cards(P[ok], V[ok], G[ok], rng)
    leaf_group = group[ok]
    log(f"{ok.sum() / 1e3:.0f} Tsd. Laubflaechen in {len(np.unique(group[ok]))} Gruppen")

    # ---- niedrige Hindernisse: am Platz ausgerichtetes 10-cm-Raster
    rest = free & ~veg & ~taken
    R = np.array([[np.cos(yaw_site), np.sin(yaw_site)], [-np.sin(yaw_site), np.cos(yaw_site)]])
    s = np.where(rest & (h > 0.13) & (h < 1.6) & (dist < 40))[0]
    w = p[s, :2] @ R.T
    lo = w.min(0) - .5
    c = np.floor((w - lo) / 0.1).astype(int)
    shp = c.max(0) + 6
    k = np.ravel_multi_index(c.T, shp)
    cnt = np.bincount(k, minlength=shp[0] * shp[1]).reshape(shp)
    top = np.zeros(shp[0] * shp[1])
    np.maximum.at(top, k, h[s])
    top = top.reshape(shp)
    walls, used = [], np.zeros(len(s), bool)
    occ = (cnt >= 2) & (top > 0.25)
    solid = cls[s] != 13
    for _ in range(80):
        best = (0, None)
        for ax in (0, 1):                                  # Laufrichtung
            g = occ if ax == 0 else occ.T
            band = ndimage.binary_closing(g[:, :-1] | g[:, 1:], np.ones((9, 1)))
            pad = np.pad(band, ((1, 1), (0, 0))).astype(np.int8)
            d = np.diff(pad, axis=0)
            u1, c1 = np.where(d.T == 1)
            u2, c2 = np.where(d.T == -1)
            if len(c1) and (c2 - c1).max() > best[0]:
                m = int(np.argmax(c2 - c1))
                best = (int((c2 - c1)[m]), (ax, int(c1[m]), int(c2[m]), int(u1[m])))
        if best[0] < 18:                                   # kuerzer als 1,8 m: keine Mauer
            break
        ax, a0, a1, pj = best[1]
        g = occ if ax == 0 else occ.T
        fill = g[a0:a1].mean(0)
        j0, j1 = pj, pj + 1
        while j0 > 0 and fill[j0 - 1] > .35 and j1 - j0 < 8:
            j0 -= 1
        while j1 < len(fill) - 1 and fill[j1 + 1] > .35 and j1 - j0 < 8:
            j1 += 1
        along, perp = (w[:, ax] - lo[ax]) / .1, (w[:, 1 - ax] - lo[1 - ax]) / .1
        a = np.where((along >= a0 - 1) & (along < a1 + 1) & (perp >= j0 - 1.5) & (perp < j1 + 2.5) & ~used)[0]
        g[a0:a1, max(j0 - 2, 0):j1 + 3] = False
        core = a[(perp[a] >= j0) & (perp[a] < j1 + 1)]
        if len(core) < 60 or np.isin(cls[s[core]], [13, 8]).mean() > .5:
            continue
        ht = float(np.percentile(top.ravel()[k[core]], 50)) - .02
        # Ausgleichsgerade, falls die Mauer nicht exakt zum Raster parallel ist
        q = w[core]
        u = np.array([1., 0.]) if ax == 0 else np.array([0., 1.])
        if best[0] > 40:
            c0 = q.mean(0)
            slope = np.polyfit(q[:, ax] - c0[ax], q[:, 1 - ax] - c0[1 - ax], 1)[0]
            if abs(slope) < .05:
                u = np.array([1., slope]) if ax == 0 else np.array([slope, 1.])
                u /= np.linalg.norm(u)
        nn = np.array([-u[1], u[0]])
        c0 = q.mean(0)
        e0, e1 = np.percentile((q - c0) @ u, [.5, 99.5])
        v = (q - c0) @ nn
        t0_, t1_ = np.percentile(v, [2, 98])
        t0_, t1_ = face(v, t0_, 1, .15), face(v, t1_, -1, .15)
        t0_, t1_ = min(t0_, t1_), max(t0_, t1_)
        thick, src = t1_ - t0_, "measured"
        if thick < .40:                                    # nur die Vorderseite gesehen: vom Betrachter weg ergaenzen
            v = T @ R.T - c0
            m = v[np.argmin(np.linalg.norm(v, axis=1))] @ nn
            t0_, t1_ = (t1_ - .40, t1_) if m > 0 else (t0_, t0_ + .40)
            thick, src = .40, "assumed"
        cxy = (c0 + u * (e0 + e1) / 2 + nn * (t0_ + t1_) / 2) @ R
        uw = u @ R
        i = s[core]
        f = i[has[i] & (h[i] > .15)]
        walls.append(dict(x=float(cxy[0]), y=float(cxy[1]), z=float(np.median(ground(p[i, :2]))), yaw=float(np.arctan2(uw[1], uw[0])),
                          length=float(e1 - e0), thickness=float(thick), height=ht, cls=int(np.bincount(cls[i], minlength=256).argmax()),
                          rgb=np.median(rgb[f], 0).tolist() if len(f) else [140, 130, 125], thickness_from=src))
        used[a] = True
    cnt = np.bincount(k[~used], minlength=shp[0] * shp[1]).reshape(shp)
    mask = ndimage.binary_closing(cnt >= 2, np.ones((3, 3)), iterations=2)
    lab, n = ndimage.label(mask, np.ones((3, 3)))
    blocks = []
    comp = np.where(used, 0, lab.ravel()[k])
    order = np.argsort(comp)
    cut = np.searchsorted(comp[order], np.arange(1, n + 2))
    for j in range(1, n + 1):
        a = order[cut[j - 1]:cut[j]]
        if len(a) < 40:
            continue
        i = s[a]
        q = w[a]
        e0, e1 = np.percentile(q, 1, 0), np.percentile(q, 99, 0)
        ext = e1 - e0
        ht = float(np.percentile(h[i], 97))
        if ht < 0.2:
            continue
        col = np.median(rgb[i[has[i]]], 0).tolist() if has[i].any() else [140, 130, 125]
        cxy = (e0 + e1) / 2 @ R
        z = float(np.median(ground(p[i, :2])))
        lng, sht = max(ext), min(ext)
        name = int(np.bincount(cls[i], minlength=256).argmax())
        area = len(np.unique(k[a])) * .01
        if lng < 2.6 and ht > 0.25 and area > .3 * lng * sht and len(a) > 80:
            b = i[hits[i] >= 3]
            if len(b) < 40:
                continue
            c0 = p[b, :2].mean(0)
            rr = np.linalg.norm(p[b, :2] - c0, axis=1)
            b = b[(rr < np.percentile(rr, 96)) & (h[b] < np.percentile(h[b], 97))]
            q3 = np.r_[p[b], np.c_[p[b, :2], ground(p[b, :2]) - 0.05]]
            hl = ConvexHull(q3)
            v = q3[hl.vertices]
            idx = np.full(len(q3), -1)
            idx[hl.vertices] = np.arange(len(v))
            f = idx[hl.simplices]
            nn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
            flip = (nn * (v[f].mean(1) - v.mean(0))).sum(1) < 0
            f[flip] = f[flip][:, ::-1]
            blocks.append(dict(points=v.round(3).tolist(), faces=f.tolist(), rgb=col, cls=name, size=[float(x) for x in ext], height=ht))
            used[a] = True
    log(f"{len(walls)} Mauerstuecke, {len(blocks)} Bloecke/Findlinge")
    walls += panels
    rest[s[used]] = False

    # ---- Rest (Gelaender, Stufen, Vordaecher, Haltestelle ...): Surfel mit gemessener Normale
    i = np.where(rest & (h > 0.15) & (conf > 0))[0]
    q, cr, cg, cb, cw, n = voxel_down(p[i], 0.20, *(rgb[i, j] * (has[i] + 1e-3) for j in range(3)), has[i] + 1e-3)
    keep = n >= 3
    q, col = q[keep], (np.stack([cr, cg, cb], 1) / cw[:, None])[keep]
    tr = cKDTree(q)
    d, k = tr.query(q, k=9, distance_upper_bound=0.7, workers=-1)
    f = np.isfinite(d)
    nb, wt = q[np.where(f, k, 0)], f[..., None].astype(float)
    e = (nb - (nb * wt).sum(1, keepdims=True) / wt.sum(1, keepdims=True)) * wt
    _, E = np.linalg.eigh(np.einsum("nki,nkj->nij", e, e))
    ok = f.sum(1) >= 4
    q, col, E = q[ok], col[ok], E[ok]
    s2 = 0.125
    sv = np.stack([q + s2 * (x * E[:, :, 2] + y * E[:, :, 1]) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 1).reshape(-1, 3)
    log(f"{len(q) / 1e3:.0f} Tsd. Surfel fuer Reststrukturen")

    save_json(GEOM / "objects.json", dict(yaw_site=yaw_site, cars=cars, buses=buses, trees=trees, poles=poles, walls=walls, blocks=blocks))
    np.savez(GEOM / "objects.npz", leaf_v=lv, leaf_rgb=lc, leaf_group=leaf_group, n_trees=len(trees),
             surfel_v=sv.astype("f4"), surfel_rgb=col.astype("u1"))
    for c in cars:
        print(f"  Auto ({c['x']:6.1f},{c['y']:6.1f}) {np.degrees(c['yaw']):6.1f} Grad  {c['length']:.2f} ({c['length_from'][:4]}) x {c['width']:.2f} "
              f"({c['width_from'][:4]}) x {c['height']:.2f} m  Dachlinie {c['roof_measured'] * 100:3.0f} % gemessen  RGB {np.round(c['rgb']).astype(int).tolist()}")
    log("fertig")


if __name__ == "__main__":
    main()
