"""Schritt 4b: Fassaden als ebene, texturierte Flaechen.

Senkrechte Ebenen kommen aus den LiDAR-Punkten der Klasse 'building' (sequentielles RANSAC im
Grundriss). Die Oberkante liegt oft ueber dem LiDAR-Sichtfeld und wird aus der Grenze
Gebaeude/Himmel in den Kamerabildern bestimmt. Rueckseiten und Daecher hat niemand gesehen,
sie werden nicht erfunden.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
from scipy import ndimage
from scipy.spatial import cKDTree

from common import *
from views import Views

PX = 0.05               # m je Texturpixel
MIN_LEN = 3.0
MAX_PEN = 0.40          # mehr Durchschuesse -> keine Wand (Messung: Waende bis 0.37, Baumreihen ab 0.44)
GAP = 7.0               # Luecken bis 7 m (Baeume davor) ueberbruecken


def facade_points():
    m = np.load(CLEAN / "map.npz")
    g = np.load(GEOM / "ground.npz")
    s = (m["cls"] == 2) & (m["hag"] > 1.0) & (m["conf"] > 0.45)
    p, _ = voxel_down(m["p"][s], 0.20)
    d, k = cKDTree(p).query(p, k=12, workers=-1, distance_upper_bound=1.2)
    f = np.isfinite(d)
    q, w = p[np.where(f, k, 0)], f[..., None].astype(float)
    c = (q * w).sum(1, keepdims=True) / w.sum(1, keepdims=True)
    e = (q - c) * w
    ev, V = np.linalg.eigh(np.einsum("nki,nkj->nij", e, e) / w.sum(1)[..., None])
    nrm = V[:, :, 0]
    flat = (f.sum(1) >= 8) & (np.sqrt(np.maximum(ev[:, 0], 0)) < 0.08) & (abs(nrm[:, 2]) < 0.25)
    nrm = nrm[flat, :2] / np.linalg.norm(nrm[flat, :2], axis=1, keepdims=True)
    return p[flat] - [0, 0, float(g["z_ref"])], nrm, g


def lines(p, n, rng):
    """Sequentielles RANSAC: laengste zusammenhaengende Gerade im Grundriss, abziehen, wiederholen."""
    left, out = np.ones(len(p), bool), []
    for _ in range(80):
        idx = np.where(left)[0]
        if len(idx) < 60:
            break
        best = (0, None)
        for i in rng.choice(idx, min(250, len(idx)), replace=False):
            d = abs((p[idx, :2] - p[i, :2]) @ n[i])
            a = idx[(d < 0.25) & (abs(n[idx] @ n[i]) > 0.94)]
            t = np.sort((p[a, :2] - p[i, :2]) @ [-n[i][1], n[i][0]])
            cut = np.r_[0, np.where(np.diff(t) > GAP)[0] + 1, len(t)]
            for u, v in zip(cut[:-1], cut[1:]):
                if v - u > 40:
                    cover = len(np.unique((t[u:v] / 0.5).astype(int))) * 0.5     # belegte Laenge
                    if cover > best[0]:
                        best = (cover, (i, a, t[u], t[v - 1]))
        if best[0] < MIN_LEN:
            break
        i, a, t0, t1 = best[1]
        t = (p[a, :2] - p[i, :2]) @ [-n[i][1], n[i][0]]
        a = a[(t >= t0) & (t <= t1)]
        for _ in range(2):                                    # Ausgleichsgerade
            c = np.median(p[a, :2], 0)
            _, V = np.linalg.eigh(np.cov((p[a, :2] - p[a, :2].mean(0)).T))
            u, nn = V[:, 1], V[:, 0]
            c = p[a, :2].mean(0)
            r = (p[a, :2] - c) @ nn
            a = a[abs(r - np.median(r)) < 0.2]
        c = p[a, :2].mean(0)
        t = (p[a, :2] - c) @ u
        t0, t1 = np.percentile(t, [0.5, 99.5])
        out.append(dict(a=c + u * t0, b=c + u * t1, n_pts=len(a), rms=float(np.std((p[a, :2] - c) @ nn)),
                        z=np.percentile(p[a, 2], [1, 99]), cover=best[0]))
        near = (abs((p[:, :2] - c) @ nn) < 0.45) & ((p[:, :2] - c) @ u > t0 - .5) & ((p[:, :2] - c) @ u < t1 + .5)
        left &= ~near
    return out


def penetration(fs, z_ref):
    """Anteil der Laserstrahlen, die durch die vermeintliche Wand hindurchgehen (Baumreihe > Wand)."""
    d = np.load(SLAM / "trajectory.npz")
    traj, X, S = Trajectory(d["t"], d["T"]), d["T_ins_lidar"], Scans()
    O, P = [], []
    for i in range(0, len(S), 9):
        p, _, t = S[i]
        p, t = p[::5], t[::5]
        ref = S.stamp[i] + 0.043
        P.append(apply(traj(ref)[0], deskew(p, t, traj, X, ref)))
        O.append(np.repeat(traj(ref)[:, :3, 3] + (traj(ref)[0, :3, :3] @ X[:3, 3])[None], len(p), 0))
    O, P = np.concatenate(O), np.concatenate(P)
    O[:, 2] -= z_ref
    P[:, 2] -= z_ref
    out = []
    for f in fs:
        a, b = np.array(f["a"]), np.array(f["b"])
        L = np.linalg.norm(b - a)
        u = (b - a) / L
        n = np.array([-u[1], u[0]])
        do, dp = (O[:, :2] - a) @ n, (P[:, :2] - a) @ n
        s = np.sign(do)
        hit = abs(dp) < 0.4
        tau = do / np.where(abs(do - dp) < 1e-6, 1e-6, do - dp)
        C = O + tau[:, None] * (P - O)
        lo = max(f["z_low"], f["z0"] + 1.5)                 # auskragende Bauteile beginnen erst weiter oben
        inside = lambda Q: ((Q[:, :2] - a) @ u > 0.5) & ((Q[:, :2] - a) @ u < L - 0.5) & (Q[:, 2] > lo) & (Q[:, 2] < f["z1"] - 0.3)
        n_hit = (hit & inside(P)).sum()
        n_pass = ((dp * s < -1.0) & (tau > 0) & (tau < 1) & inside(C)).sum()
        n_thick = ((abs(dp) > 0.4) & (abs(dp) < 1.2) & inside(P)).sum()     # Baumkronen sind dick, Waende duenn
        out.append((n_pass / max(n_hit + n_pass, 1), n_thick / max(n_hit, 1)))
    return out


def tree_rows(fs, z_ref):
    """Baumreihen erkennen: um die Ebene liegt ueberwiegend Vegetation, und kaum etwas liegt genau in der Ebene."""
    m = np.load(CLEAN / "map.npz")
    s = m["hag"] > 1.5
    p, veg = m["p"][s], m["cls"][s] == 8
    out = []
    for f in fs:
        a, d = np.array(f["a"]), np.subtract(f["b"], f["a"])
        L = np.linalg.norm(d)
        u = d / L
        r = p[:, :2] - a
        q = r @ [-u[1], u[0]]
        k = (abs(q) < 1.2) & (r @ u > 0) & (r @ u < L) & (p[:, 2] - z_ref < f["z1"])
        leaf, flat = (veg[k].mean(), (abs(q[k]) < .15).mean()) if k.any() else (0, 1)
        out.append(leaf > .7 or (leaf > .45 and flat < .5))             # gemessen: Fassaden bis .62, Baumreihen ab .79
    return out


def merge_parallel(fs):
    """Fast deckungsgleiche Ebenen (< 1,2 m Abstand) zusammenfassen: die laengere bleibt."""
    keep = []
    for f in sorted(fs, key=lambda f: -np.linalg.norm(np.subtract(f["b"], f["a"]))):
        a, b = np.array(f["a"]), np.array(f["b"])
        q = a + np.linspace(0, 1, 40)[:, None] * (b - a)
        dup = np.zeros(40, bool)
        for g in keep:
            ga, gb = np.array(g["a"]), np.array(g["b"])
            L = np.linalg.norm(gb - ga)
            u = (gb - ga) / L
            if abs(u @ (b - a)) / np.linalg.norm(b - a) > 0.97 and g["z1"] > f["z1"] - 2:
                t = (q - ga) @ u
                dup |= (abs((q - ga) @ [-u[1], u[0]]) < 1.2) & (t > -0.5) & (t < L + 0.5)
        if dup.mean() < 0.6:
            keep.append(f)
    return keep


def texture(job):
    """Fassade entzerren und mitteln; Oberkante je Spalte aus der Grenze Gebaeude/Himmel."""
    i, f, z_ref, others = job
    cv2.setNumThreads(1)
    V = Views()
    a, b, z0 = np.array(f["a"]), np.array(f["b"]), f["z0"]
    L = np.linalg.norm(b - a)
    u = (b - a) / L
    top = 26.0
    px = PX if L < 60 else PX * 1.5
    W, H = int(L / px) + 1, int((top - z0) / px) + 1
    s, h = np.meshgrid((np.arange(W) + .5) * px, z0 + (np.arange(H) + .5) * px)
    P = np.stack([a[0] + u[0] * s, a[1] + u[1] * s, h + z_ref], -1).reshape(-1, 3)
    acc, w = np.zeros((H * W, 3), np.float32), np.zeros(H * W, np.float32)
    bld, sky = np.zeros(H * W, np.float32), np.zeros(H * W, np.float32)
    nrm = np.array([-u[1], u[0]])
    mid = (a + b) / 2
    view = np.array([np.r_[(V.T[k, :2, 3] - mid) @ nrm, np.linalg.norm(V.T[k, :2, 3] - mid),
                           np.r_[mid - V.T[k, :2, 3]] @ V.T[k, :2, 2]] for k in range(len(V))])
    # Kandidaten: blickt zur Fassade, nicht zu streifend; hoechstens 40, gut verteilt
    c = [k for k in range(len(V)) if view[k, 2] > -L / 2 and abs(view[k, 0]) > 3]
    c = sorted(c, key=lambda k: -abs(view[k, 0]) / (view[k, 1] ** 2 + 25) * (view[k, 2] / (view[k, 1] + 1) + 1.2))[:90:2]
    side = 0.0
    for k in c:
        uv, z = V.project(k, P)
        vis = (z > 2) & (uv[:, 0] > 5) & (uv[:, 0] < 1922) & (uv[:, 1] > 5) & (uv[:, 1] < 1194)
        if vis.sum() < 500:
            continue
        im, _, lab = V.load(k, [2])
        # Spalten, deren Sichtlinie vorher eine andere Fassade kreuzt, sind bis zu deren Hoehe verdeckt
        cam = V.T[k, :3, 3] - [0, 0, z_ref]
        sx = a + u * ((np.arange(W) + .5) * px)[:, None]
        hid = np.zeros((H, W), bool)
        for oa, ob, oz in others:
            r, q = sx - cam[:2], np.array(ob) - oa
            den = r[:, 0] * q[1] - r[:, 1] * q[0]
            den = np.where(abs(den) < 1e-9, 1e-9, den)
            e = np.array(oa) - cam[:2]
            tau, sig = (e[0] * q[1] - e[1] * q[0]) / den, (e[0] * r[:, 1] - e[1] * r[:, 0]) / den
            x = (tau > 0.02) & (tau < 0.985) & (sig > 0) & (sig < 1)
            if x.any():
                hz = cam[2] + tau[None, x] * (h[:, :1] - cam[2])
                hid[:, x] |= hz < oz + 0.5
        vis &= ~hid.ravel()
        if vis.sum() < 500:
            continue
        idx = np.where(vis)[0]
        col, _ = V.sample(im, np.ones(lab.shape, np.uint8), uv[idx])
        l = lab[uv[idx, 1].astype(int), uv[idx, 0].astype(int)]
        g = (abs(view[k, 0]) / view[k, 1]) / view[k, 1] ** 2 * 1e3
        o = l == 2
        acc[idx[o]] += col[o] * g
        w[idx[o]] += g
        bld[idx[o]] += g
        sky[idx[l == 10]] += g
        side += np.sign(view[k, 0]) * g
    acc, w = acc.reshape(H, W, 3), w.reshape(H, W)
    bld, sky = bld.reshape(H, W), sky.reshape(H, W)
    known = w > 0
    if known.mean() < 0.02:
        return i, None
    # Oberkante: je Spalte die Hoehe, ab der Himmel ueberwiegt und darunter Gebaeude liegt
    k = max(int(0.5 / px), 1)
    B, S = (ndimage.uniform_filter1d(x, 2 * k + 1, axis=1) for x in (bld, sky))
    topz = np.full(W, np.nan)
    hh = z0 + (np.arange(H) + .5) * px
    for x in range(W):
        ok = np.where(B[:, x] + S[:, x] > 0)[0]
        if len(ok) < 10:
            continue
        bb, ss = np.cumsum(B[ok, x]), np.cumsum(S[ok, x])
        score = bb + (ss[-1] - ss)                       # unten Gebaeude + oben Himmel
        j = int(np.argmax(score))
        if ss[-1] - ss[j] > 0.15 * score[j]:             # nur wenn dort wirklich Himmel gesehen wurde
            topz[x] = hh[ok[j]]
    seen = np.isfinite(topz)
    z_top = float(np.nanmedian(topz)) if seen.mean() > 0.15 else f["z1"]
    if seen.mean() > 0.15:
        topz = ndimage.median_filter(np.interp(np.arange(W), np.where(seen)[0], topz[seen]), int(4 / px) | 1, mode="nearest")
    else:
        topz = np.full(W, f["z1"])
    if f["z1"] < f["lidar_limit"] - 1.0:
        # Der LiDAR haette hoeher sehen koennen: seine Oberkante gilt, sonst zaehlt das Gebaeude dahinter mit
        topz = np.minimum(topz, f["z1"] + 0.3)
        z_top = min(z_top, f["z1"])
    hcut = int(min((topz.max() - z0) / px + 2, H))
    tex = acc[:hcut] / np.maximum(w[:hcut], 1e-9)[..., None]
    kn = known[:hcut] & (w[:hcut] > 0.02 * w.max())
    # Luecken (Baeume davor) aus der Umgebung fuellen, waagerecht bevorzugt
    out, have = np.where(kn[..., None], tex, 0), kn.copy()
    for sg in ((1, 3), (2, 10), (4, 30), (12, 90), (60, 250)):
        ww = ndimage.gaussian_filter(kn.astype(np.float32), sg)
        v = np.stack([ndimage.gaussian_filter(np.where(kn, tex[..., q], 0), sg) for q in range(3)], -1)
        new = ~have & (ww > 0.03)
        out[new] = v[new] / ww[new][:, None]
        have |= new
    out[~have] = tex[kn].mean(0) if kn.any() else 128
    name = f"facade_{i:02d}.jpg"
    cv2.imwrite(str(GEOM / "textures" / name), np.clip(out, 0, 255).astype(np.uint8)[::-1, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    n = max(int(L / 1.0), 1) + 1
    xs = np.linspace(0, L, n)
    return i, dict(texture=name, tex_h=hcut * px, tex_w=W * px, side=float(np.sign(side)) or 1.0, s=xs.tolist(),
                   top=np.interp(xs, (np.arange(W) + .5) * px, topz).tolist(), top_median=z_top,
                   top_from="camera" if seen.mean() > 0.15 else "lidar", observed=float(kn.mean()), views=len(c))


def main():
    t0 = time.time()
    p, n, g = facade_points()
    print(f"[{time.time() - t0:.0f} s] {len(p)} ebene Fassadenpunkte", flush=True)
    F = lines(p, n, np.random.default_rng(3))
    z, lo, cell = g["z"], g["lo"], float(g["cell"])
    fs = []
    for f in F:
        xy = f["a"] + np.linspace(0, 1, 30)[:, None] * (f["b"] - f["a"])
        ij = np.clip(np.floor(xy / cell).astype(int) - lo, 0, np.array(z.shape) - 1)
        zb = float(z[ij[:, 0], ij[:, 1]].min())
        if f["z"][1] - zb < 2.2:
            continue                                         # Stufen, Mauern: macht 4c
        if np.linalg.norm(f["b"] - f["a"]) < 2:
            continue
        fs.append(dict(a=f["a"].tolist(), b=f["b"].tolist(), z0=round(zb - 0.3, 2), z1=float(f["z"][1]), z_low=float(f["z"][0]), rms=f["rms"],
                       n_pts=f["n_pts"], cover=f["cover"]))
    pen = penetration(fs, float(g["z_ref"]))
    print(f"[{time.time() - t0:.0f} s] Durchlaessigkeit: " + " ".join(f"{i}:{x:.2f}/{y:.2f}" for i, (x, y) in enumerate(pen)), flush=True)
    if "--test" in sys.argv:
        return
    fs = [dict(f, penetration=float(x), thickness=float(y)) for f, (x, y) in zip(fs, pen) if x < MAX_PEN and not (x > 0.25 and y > 1.0)]
    n0 = len(fs)
    trees = tree_rows(fs, float(g["z_ref"]))
    fs = [f for f, t in zip(fs, trees) if not t]
    print("Baumreihen verworfen:", sum(trees))
    fs = [f for f in merge_parallel(fs) if f["thickness"] < 1.5]
    # groesste Hoehe, die der LiDAR (+12 Grad) an dieser Fassade erfassen konnte
    T = np.load(SLAM / "trajectory.npz")["T"][::50, :2, 3]
    for f in fs:
        d = np.linalg.norm(T - (np.array(f["a"]) + f["b"]) / 2, axis=1)
        f["lidar_limit"] = float(1.1 + min(np.percentile(d, 90), 100) * np.tan(np.radians(12)))
    print(f"[{time.time() - t0:.0f} s] {len(fs)} Fassadenflaechen, {len(pen) - n0} durchlaessige und {n0 - sum(trees) - len(fs)} doppelte verworfen", flush=True)
    for x in (GEOM / "textures").glob("facade_*.jpg"):
        x.unlink()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 4))) as ex:
        for i, r in ex.map(texture, [
                (i, f, float(g["z_ref"]), [(o["a"], o["b"], o["z1"]) for j, o in enumerate(fs) if j != i])
                for i, f in enumerate(fs)]):
            if r:
                fs[i].update(r)
    save_json(GEOM / "buildings.json", fs)
    for i, f in enumerate(fs):
        L = np.linalg.norm(np.subtract(f["b"], f["a"]))
        print(f"  {i:2d} L={L:5.1f} m  Mitte=({(f['a'][0] + f['b'][0]) / 2:6.1f},{(f['a'][1] + f['b'][1]) / 2:6.1f})  LiDAR bis {f['z1']:4.1f} m  "
              f"Oberkante {f.get('top_median', float('nan')):4.1f} m ({f.get('top_from', '-')})  rms {f['rms'] * 100:.0f} cm  gesehen {f.get('observed', 0) * 100:.0f} %")
    print(f"[{time.time() - t0:.0f} s] fertig")


if __name__ == "__main__":
    main()
