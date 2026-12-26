"""Schritt 3b: Karte aufbauen, Klassen aus den Bildern uebertragen, bereinigen.

- alle Scans mit der SLAM-Trajektorie in 5-cm-Voxel summieren
- jeder Punkt bekommt Klasse und Farbe aus dem zeitgleichen Kamerabild (Mehrheitsentscheid je Voxel)
- Voxel, durch die spaeter hindurchgemessen wurde, sind bewegte Objekte -> entfernen
- Phantome (Spiegelungen in Autoscheiben und Lack) und alles im selbst befahrenen Streifen -> entfernen
- isolierte Voxel sind Rauschen -> entfernen
- Bodenmodell (0,25 m) und Hoehe ueber Boden je Voxel
"""
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from common import *

VOX = 0.05
WORKERS = int(os.environ.get("WORKERS", 5))   # je Worker ca. 0,7 GB
GROUND = [0, 1, 9]                 # road, sidewalk, terrain
MOVABLE = [11, 12, 13, 14, 15, 16, 17, 18]
CELL = 0.25


def setup():
    s = np.load(SLAM / "trajectory.npz")
    X = s["T_ins_lidar"]
    T_cam_lidar, *cam = load_camera()
    return Trajectory(s["t"], s["T"]), X, X @ inv(T_cam_lidar), cam


def accumulate(rng):
    cv2.setNumThreads(1)
    traj, X, Tc, cam = setup()
    S = Scans()
    imgs = [x for x in load_json(EXTRACT / "images.json") if (CLEAN / "labels" / (x["file"][:-4] + ".png")).exists()]
    ti = np.array([x["t"] for x in imgs])
    cache, P, L, W, C, I, TT = {}, [], [], [], [], [], []
    for i in range(*rng):
        p, inten, t = S[i]
        r = np.linalg.norm(p, axis=1)
        ok = (r > 1.5) & (r < 120)
        p, inten, t = p[ok], inten[ok], t[ok]
        mid = S.stamp[i] + 0.043
        k = int(np.argmin(abs(ti - mid)))
        use = abs(ti[k] - mid) < 0.16
        ref = ti[k] if use else mid
        q = deskew(p, t, traj, X, ref)
        lab, wgt, rgb = np.full(len(q), 255, np.uint8), np.zeros(len(q), np.uint8), np.zeros((len(q), 3), np.uint8)
        if use:
            if k not in cache:
                l = cv2.imread(str(CLEAN / "labels" / (imgs[k]["file"][:-4] + ".png")), cv2.IMREAD_UNCHANGED)[..., 0]
                ker = np.ones((5, 5), np.uint8)
                cache = {k: (l, cv2.erode(l, ker) == cv2.dilate(l, ker),
                             cv2.imread(str(EXTRACT / "images" / imgs[k]["file"])))}
            l, core, im = cache[k]
            u = apply(inv(Tc), q)
            z = u[:, 2]
            x, y = np.clip(camera_pixels(u, *cam), -9, 9999).T.round().astype(int)
            f = np.where((z > 0.5) & (x >= 0) & (y >= 0) & (x < l.shape[1]) & (y < l.shape[0]))[0]
            lab[f] = l[y[f], x[f]]
            wgt[f] = np.where(core[y[f], x[f]], 4, 1)
            rgb[f] = im[y[f], x[f]][:, ::-1]
            wgt[(lab == 10) | (lab > 18)] = 0           # Himmel und unklassifizierte Pixel zaehlen nicht
        P.append(apply(traj(ref)[0], q).astype("f4"))
        L.append(lab), W.append(wgt), C.append(rgb), I.append(inten), TT.append(np.full(len(q), i, "i2"))
    P, L, W, C, I, TT = map(np.concatenate, (P, L, W, C, I, TT))
    ids, inv_, n = np.unique(voxel_ids(P, VOX), return_inverse=True, return_counts=True)
    m = len(ids)
    s = np.stack([np.bincount(inv_, P[:, k], m) for k in range(3)], 1)
    v = W > 0
    # Stimmen duenn besetzt halten: Schluessel = Voxelindex * 32 + Klasse
    vk, vi = np.unique(inv_[v].astype("i8") * 32 + L[v], return_inverse=True)
    votes = np.bincount(vi, W[v]).astype("f4")
    col = np.stack([np.bincount(inv_[v], C[v, k], m) for k in range(3)], 1).astype("f4")
    first, last = np.full(m, 32767, "i2"), np.full(m, -1, "i2")
    np.minimum.at(first, inv_, TT)
    np.maximum.at(last, inv_, TT)
    return (ids, s, n.astype("i4"), (ids[vk >> 5], (vk & 31).astype("u1"), votes), col,
            np.bincount(inv_[v], minlength=m).astype("i4"), np.bincount(inv_, I, m).astype("f4"), first, last)


def merge(parts):
    u, k = np.unique(np.concatenate([p[0] for p in parts]), return_inverse=True)
    m = len(u)

    def add(j):
        a = np.concatenate([p[j] for p in parts])
        if a.ndim == 1:
            return np.bincount(k, a, m)
        return np.stack([np.bincount(k, a[:, c], m) for c in range(a.shape[1])], 1)

    n, nc = add(2), add(5)
    first, last = np.full(m, 32767, "i2"), np.full(m, -1, "i2")
    np.minimum.at(first, k, np.concatenate([p[7] for p in parts]))
    np.maximum.at(last, k, np.concatenate([p[8] for p in parts]))
    # Mehrheitsklasse und Stimmenanteil
    vox = np.searchsorted(u, np.concatenate([p[3][0] for p in parts]))
    key, ki = np.unique(vox * 32 + np.concatenate([p[3][1] for p in parts]), return_inverse=True)
    w = np.bincount(ki, np.concatenate([p[3][2] for p in parts]))
    total = np.bincount(key >> 5, w, m)
    o = np.lexsort((w, key >> 5))
    best = o[np.r_[np.diff(key[o] >> 5) != 0, True]] if len(o) else o
    cls, conf = np.full(m, 255, "u1"), np.zeros(m, "f4")
    cls[key[best] >> 5] = key[best] & 31
    conf[key[best] >> 5] = w[best] / total[key[best] >> 5]
    return dict(p=add(1) / n[:, None], n=n.astype("i4"), cls=cls, conf=conf,
                rgb=(add(4) / np.maximum(nc, 1)[:, None]).astype("u1"), has_rgb=nc > 0,
                inten=(add(6) / n).astype("f4"), first=first, last=last)


def see_through(args):
    """Zaehlt je Voxel, wie oft ein Strahl deutlich dahinter endete (= dort war frei)."""
    scans, path = args
    traj, X, *_ = setup()
    S, P = Scans(), np.load(path)
    free, hit = np.zeros(len(P), "u2"), np.zeros(len(P), "u2")
    res = np.radians(0.25)
    for i in scans:
        p, _, t = S[i]
        ref = S.stamp[i] + 0.043
        q = apply(inv(X), deskew(p, t, traj, X, ref))
        r = np.linalg.norm(q, axis=1)
        a = ((np.arctan2(q[:, 1], q[:, 0]) + 1.1) / res).astype(int)
        e = ((np.arcsin(q[:, 2] / r) + 0.3) / res).astype(int)
        ok = (a >= 0) & (a < 520) & (e >= 0) & (e < 140)
        near = np.full((520, 140), np.inf)
        np.minimum.at(near, (a[ok], e[ok]), r[ok])
        near = ndimage.minimum_filter(near, 3)          # nur eindeutige Faelle zaehlen
        w = apply(inv(traj(ref)[0] @ X), P)
        rv = np.linalg.norm(w, axis=1)
        g = np.where((rv < 45) & (w[:, 0] > 0.5 * rv))[0]
        w, rv = w[g], rv[g]
        a = ((np.arctan2(w[:, 1], w[:, 0]) + 1.1) / res).astype(int)
        e = ((np.arcsin(w[:, 2] / rv) + 0.3) / res).astype(int)
        ok = (a >= 0) & (a < 520) & (e >= 0) & (e < 140)
        d = near[a[ok], e[ok]] - rv[ok]
        free[g[ok]] += np.isfinite(d) & (d > 0.5 + 0.02 * rv[ok])
        hit[g[ok]] += abs(d) < 0.2 + 0.01 * rv[ok]
    return free, hit


def ground_model(p, cls):
    """Hoehenraster aus Bodenpunkten: unteres Perzentil, morphologisch gefiltert, Luecken geglaettet gefuellt."""
    lo = np.floor(p[:, :2].min(0) / CELL).astype(int)
    q = np.floor(p[:, :2] / CELL).astype(int) - lo
    shape = tuple(q.max(0) + 1)
    # grob: niedrigste Flaeche je 1-m-Zelle, dann nur Punkte nahe dieser Flaeche verwenden
    k = 4
    qc = q // k
    zmin = np.full((shape[0] // k + 1, shape[1] // k + 1), np.nan)
    g = np.isin(cls, GROUND)
    order = np.lexsort((p[g, 2], qc[g, 1], qc[g, 0]))
    qq, zz = qc[g][order], p[g, 2][order]
    key = qq[:, 0] * zmin.shape[1] + qq[:, 1]
    st = np.r_[0, np.where(np.diff(key))[0] + 1]
    cnt = np.diff(np.r_[st, len(key)])
    zmin.flat[key[st]] = zz[st + (0.2 * cnt).astype(int)]
    zmin[np.bincount(key, minlength=zmin.size).reshape(zmin.shape) < 5] = np.nan
    med = ndimage.generic_filter(zmin, lambda v: np.nanmedian(v) if np.isfinite(v).sum() > 2 else np.nan, 7)
    zmin[abs(zmin - med) > 0.35] = np.nan
    idx = ndimage.distance_transform_edt(np.isnan(zmin), return_distances=False, return_indices=True)
    coarse = ndimage.gaussian_filter(zmin[tuple(idx)], 1.0)
    zc = ndimage.map_coordinates(coarse, [(q[:, 0] + .5) / k - .5, (q[:, 1] + .5) / k - .5], order=1, mode="nearest")
    near = (abs(p[:, 2] - zc) < 0.25) & (g | (cls == 255))
    key = q[near, 0] * shape[1] + q[near, 1]
    order = np.lexsort((p[near, 2], key))
    key, zz = key[order], p[near, 2][order]
    st = np.r_[0, np.where(np.diff(key))[0] + 1]
    cnt = np.diff(np.r_[st, len(key)])
    z = np.full(shape, np.nan)
    ok = cnt >= 3
    z.flat[key[st[ok]]] = zz[(st + cnt // 2)[ok]]       # Median
    # Untergrenze aus allen Klassen: Strasse vor Mauern heisst oft "wall", unter Autos "car"
    a = abs(p[:, 2] - zc) < 0.6
    key = q[a, 0] * shape[1] + q[a, 1]
    order = np.lexsort((p[a, 2], key))
    key, zz = key[order], p[a, 2][order]
    st = np.r_[0, np.where(np.diff(key))[0] + 1]
    cnt = np.diff(np.r_[st, len(key)])
    q10, q50, q90 = (zz[st + (f * (cnt - 1)).astype(int)] for f in (.1, .5, .9))
    low = np.full(shape, np.nan)
    ok = cnt >= 4
    low.flat[key[st[ok]]] = q10[ok]
    flat = ok & (q90 - q10 < 0.10)
    f = np.full(shape, np.nan)
    f.flat[key[st[flat]]] = q50[flat]
    z = np.where(np.isnan(z), f, z)
    return z, lo, coarse, zc, low


def main():
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.1f} s] {s}", flush=True)
    S = Scans()
    e = np.linspace(0, len(S), 41).astype(int)
    with ProcessPoolExecutor(WORKERS) as ex:
        m = merge(list(ex.map(accumulate, zip(e[:-1], e[1:]))))
        log(f"{len(m['p']) / 1e6:.2f} Mio Voxel")
        # Rauschen: Voxel mit zu wenig Nachbarn in 15 cm (in der Ferne grosszuegiger)
        tree = cKDTree(m["p"])
        nn = tree.query(m["p"], k=6, workers=-1)[0][:, 5]
        keep = (nn < 0.30) & ((m["n"] >= 2) | (nn < 0.15))
        m = {k: v[keep] for k, v in m.items()}
        log(f"{(~keep).sum() / 1e3:.0f} Tsd. isolierte Voxel entfernt")
        # Klassen, fehlende aus der Nachbarschaft
        cls = m["cls"]
        have = cls != 255
        d, k = cKDTree(m["p"][have]).query(m["p"][~have], workers=-1, distance_upper_bound=0.4)
        cls[~have] = np.where(np.isfinite(d), cls[have][np.minimum(k, have.sum() - 1)], 255)
        log(f"Klassen: {have.mean() * 100:.0f} % direkt aus Bildern, {(cls == 255).mean() * 100:.0f} % ohne Klasse")
        z, lo, coarse, zc, low = ground_model(m["p"], cls)
        hag = m["p"][:, 2] - zc
        log("Bodenmodell fertig")
        # bewegte Objekte: nur Voxel ueber dem Boden pruefen; Vegetation ist durchlaessig, daher nur nahe am Fahrweg
        way = cKDTree(np.load(SLAM / "trajectory.npz")["T"][::5, :2, 3]).query(m["p"][:, :2], workers=-1)[0]
        test = np.where((hag > 0.25) & (hag < 4) & (cls != 2) & ((cls != 8) | (way < 10)))[0]
        tmp = CLEAN / "_vox.npy"
        np.save(tmp, m["p"][test].astype("f4"))
        parts = np.array_split(np.arange(0, len(S), 4), 4 * WORKERS)
        r = list(ex.map(see_through, [(x, tmp) for x in parts]))
        tmp.unlink()
    free, hit = np.zeros(len(cls), "i4"), np.zeros(len(cls), "i4")
    free[test], hit[test] = sum(x[0].astype("i4") for x in r), sum(x[1].astype("i4") for x in r)
    see = (free >= 4) & (free > 2 * hit)
    dyn = see & (cls != 8)
    # Autoscheiben sind ebenfalls durchlaessig. Bewegt ist nur, was als zusammenhaengender Fleck
    # hoechstens 10 s lang gesehen wurde.
    idx = np.where(dyn)[0]
    lab = DBSCAN(eps=0.6, min_samples=30).fit_predict(m["p"][idx])
    span = (m["last"][idx] - m["first"][idx]).astype(int)
    for c in np.unique(lab):
        g = lab == c
        if c < 0 or np.median(span[g]) > 100 or m["last"][idx][g].max() - m["first"][idx][g].min() > 200:
            dyn[idx[g]] = False
    log(f"bewegt: {dyn.sum()} Voxel, davon {np.isin(cls[dyn], MOVABLE).sum()} Person/Fahrzeug")
    # Phantome: Cluster, der ganz durchsichtig ist. Autoscheiben und Zaeune haben dagegen immer feste Voxel daneben
    idx, tr = np.where(see)[0], cKDTree(m["p"][test])
    lab = DBSCAN(eps=0.4, min_samples=20).fit_predict(m["p"][idx])
    ghost = (way < 0.4) & (hag > 0.25) & (hag < 1.6)          # hier ist das Messfahrzeug selbst gefahren
    log(f"im befahrenen Streifen: {ghost.sum()} Voxel")
    for c in range(lab.max() + 1):
        i = idx[lab == c]
        g = test[np.unique(np.concatenate(tr.query_ball_point(m["p"][i], 0.3)))]
        if (free[g] > hit[g]).mean() > 0.9 and ((hit[g] >= 3) & (free[g] <= hit[g])).mean() < 0.07:
            ghost[g[free[g] > hit[g]]] = True
            q = m["p"][i].mean(0)
            print(f"      Phantom bei ({q[0]:6.1f},{q[1]:6.1f}), {np.median(hag[i]):.1f} m ueber Boden, {len(g)} Voxel, Klasse {np.bincount(cls[g]).argmax()}, "
                  f"{way[i].min():.1f} m neben dem Fahrweg")
    log(f"Phantome und Fahrschlauch: {(ghost & ~dyn).sum()} Voxel")
    dyn |= ghost
    np.savez(CLEAN / "removed_dynamic.npz", p=m["p"][dyn].astype("f4"), cls=cls[dyn], first=m["first"][dyn], last=m["last"][dyn])
    st = ~dyn
    np.savez(CLEAN / "map.npz", p=m["p"][st].astype("f4"), cls=cls[st], rgb=m["rgb"][st], has_rgb=m["has_rgb"][st],
             inten=m["inten"][st], n=m["n"][st], hag=hag[st].astype("f4"), free=free[st].astype("u2"), hit=hit[st].astype("u2"),
             conf=m["conf"][st])
    np.savez(CLEAN / "ground_raw.npz", z=z, lo=lo, cell=CELL, coarse=coarse, low=low)
    names = load_json(CLEAN / "label_names.json")
    log("Voxel je Klasse (Tsd.): " + ", ".join(f"{names.get(str(c), 'ohne')} {n / 1e3:.0f}" for c, n in
        zip(*np.unique(cls[st], return_counts=True))))
    log(f"Bodenraster {z.shape}, {np.isfinite(z).mean() * 100:.0f} % gemessen")


if __name__ == "__main__":
    main()
