"""Schritt 4a: Bodennetz (0,25 m) mit Orthofoto-Textur (2 cm) aus den Kamerabildern."""
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
from scipy import ndimage

from common import *
from views import Views

STEP = 160              # Zellen je Kachel = 40 m
TILE = 40.96            # m Texturbreite (2048 px, 2 cm/px), d. h. 0,48 m Rand je Seite
PX = 2048
NEAR = 18.0             # m, bis hier wird aus Bildern texturiert, dahinter aus LiDAR-Farben
GROUND = [0, 1, 9]


def fill(a, known, sigmas=(1, 2, 4, 8, 16, 32)):
    """Luecken mit immer breiterer normierter Faltung schliessen."""
    out, have = np.where(known[..., None], a, 0.0), known.copy()
    for s in sigmas:
        w = ndimage.gaussian_filter(known.astype(float), s)
        v = np.stack([ndimage.gaussian_filter(np.where(known, a[..., c], 0.0), s) for c in range(a.shape[-1])], -1)
        new = ~have & (w > 0.02)
        out[new] = v[new] / w[new][:, None]
        have |= new
    if not have.all():
        idx = ndimage.distance_transform_edt(~have, return_distances=False, return_indices=True)
        out = out[tuple(idx)]
    return out


def heights():
    g = np.load(CLEAN / "ground_raw.npz")
    z, lo, cell = g["z"], g["lo"], float(g["cell"])
    T = np.load(SLAM / "trajectory.npz")["T"][::25, :2, 3]
    # Bereich: gemessen (Luecken bis 4 m geschlossen) und hoechstens 45 m von der Fahrspur
    known = np.isfinite(z)
    dens = ndimage.uniform_filter(known.astype(float), 9)
    near = np.ones(z.shape, bool)
    ij = np.floor(T / cell).astype(int) - lo
    near[ij[:, 0], ij[:, 1]] = False
    near = ndimage.distance_transform_edt(near) * cell < 45
    roi = ndimage.binary_closing(np.pad((dens > 0.25) & near, 20), iterations=9)[20:-20, 20:-20]
    roi = ndimage.binary_fill_holes(roi)
    lab, n = ndimage.label(roi)
    roi = lab == lab[ij[0, 0], ij[0, 1]]
    # Ausreisser gegen den lokalen Median, dann fuellen und glaetten
    base = fill(z[..., None], known)[..., 0]
    med = ndimage.median_filter(base, 7)
    ok = known & (abs(z - med) < 0.12)
    # Mauerkronen und Findlinge sind kein Boden: Messwerte, die im Umkreis von 1 m deutlich tieferen Boden haben.
    # Muss vor dem Fuellen passieren, sonst wachsen die Kronen in die Messluecke dahinter.
    disk = np.hypot(*np.mgrid[-4:5, -4:5]) <= 4
    low = ndimage.percentile_filter(np.where(np.isnan(g["low"]), 9.0, g["low"]), 8, footprint=disk)   # robust gegen Geisterpunkte
    ok &= z - low < 0.2
    for _ in range(2):
        ok &= z - ndimage.grey_erosion(np.where(ok, z, 9.0), footprint=disk) < 0.2
    # kleine, isolierte Messinseln verwerfen
    lab, n = ndimage.label(ok, np.ones((3, 3)))
    ok &= np.bincount(lab.ravel())[lab] > 12
    zf = fill(z[..., None], ok)[..., 0]
    zs = ndimage.gaussian_filter(ndimage.median_filter(zf, 3), 1.2)
    return zs, roi, ok, lo, cell


def object_mask(k):
    """Pixel, die laut LiDAR von Objekten ueber dem Boden verdeckt sind (auch wenn die Klasse 'Boden' sagt)."""
    V, P = Views(), np.load(GEOM / "_obj.npy", mmap_mode="r")
    c, f = V.T[k, :3, 3], V.T[k, :3, 2]
    d = P[:, :2] - c[:2]
    fwd = d @ f[:2]
    q = P[(fwd > 0.6) & (fwd < 30) & (abs(d @ [-f[1], f[0]]) < fwd + 1)]
    u, z = V.project(k, q)
    ok = (z > 0.5) & (u[:, 0] >= 0) & (u[:, 1] >= 0) & (u[:, 0] < 1927) & (u[:, 1] < 1199)
    u, z = u[ok].astype(int), z[ok]
    m = np.zeros((1200, 1928), np.uint8)
    for a, b in ((0, 4), (4, 7), (7, 12), (12, 30)):
        t = np.zeros_like(m)
        g = (z >= a) & (z < b)
        t[u[g, 1], u[g, 0]] = 1
        s = int(0.09 * V.K[0, 0] / max(a, 2.0)) | 1       # Voxelabstand plus Reserve in Pixeln
        m |= cv2.dilate(t, np.ones((s, s), np.uint8))
    m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8)), np.ones((7, 7), np.uint8))
    cv2.imwrite(str(GEOM / "_masks" / f"{k}.png"), m)


def tile_texture(a):
    ix, iy, x0, y0, z0, lo, cell, low, zs = a
    cv2.setNumThreads(1)
    V = Views()
    res = TILE / PX
    gx, gy = np.meshgrid(x0 + (np.arange(PX) + .5) * res, y0 + (np.arange(PX) + .5) * res)   # Zeile = y
    m = lambda A, order=1: ndimage.map_coordinates(A, [gx / cell - lo[0] - .5, gy / cell - lo[1] - .5], order=order, mode="nearest")
    gz = m(zs).astype(np.float32)
    acc, wsum = np.zeros((PX, PX, 3), np.float32), np.zeros((PX, PX), np.float32)
    for k in range(len(V)):
        c, f = V.T[k, :3, 3], V.T[k, :3, 2]
        # Rechteck um den Sichtbereich vor der Kamera
        a0 = np.arctan2(f[1], f[0]) + np.radians([-44, -22, 0, 22, 44])
        cx, cy = np.r_[c[0], c[0] + NEAR * np.cos(a0)], np.r_[c[1], c[1] + NEAR * np.sin(a0)]
        i0, i1 = np.clip([(cx.min() - x0) / res, (cx.max() - x0) / res], 0, PX).astype(int)
        j0, j1 = np.clip([(cy.min() - y0) / res, (cy.max() - y0) / res], 0, PX).astype(int)
        if i1 - i0 < 2 or j1 - j0 < 2:
            continue
        sx, sy = gx[j0:j1, i0:i1], gy[j0:j1, i0:i1]
        d = np.hypot(sx - c[0], sy - c[1])
        fwd = (sx - c[0]) * f[0] + (sy - c[1]) * f[1]
        s = np.where((d < NEAR) & (fwd > 0.68 * d) & (d > 1.2))
        if not len(s[0]):
            continue
        p = np.stack([sx[s], sy[s], gz[j0:j1, i0:i1][s]], 1)
        u, z = V.project(k, p)
        if (u[:, 1] < 1200).sum() == 0:
            continue
        im, mask, _ = V.load(k, GROUND)
        mask = mask & (cv2.imread(str(GEOM / "_masks" / f"{k}.png"), cv2.IMREAD_UNCHANGED) == 0)
        col, ok = V.sample(im, mask, u)
        # weicher Bildrand vermeidet sichtbare Naehte
        rim = np.minimum.reduce([u[:, 0], 1927 - u[:, 0], 1199 - u[:, 1]]) / 260
        w = np.where(ok, (3.0 / d[s]) ** 5 * np.clip(rim, 0.01, 1) ** 2, 0).astype(np.float32)
        jj, ii = s[0] + j0, s[1] + i0
        acc[jj, ii] += col * w[:, None]
        wsum[jj, ii] += w
    far = np.stack([m(low[..., k]) for k in range(3)], -1)
    alpha = np.clip(wsum / (3.0 / 16) ** 5 * 3, 0, 1)[..., None]
    alpha = np.minimum(alpha, cv2.GaussianBlur((alpha[..., 0] > .5).astype(np.float32), (0, 0), 12)[..., None] ** 2)
    out = alpha * acc / np.maximum(wsum, 1e-12)[..., None] + (1 - alpha) * far
    name = f"ground_{ix}_{iy}.jpg"
    # USD: v zeigt nach oben, also Zeilen umdrehen
    cv2.imwrite(str(GEOM / "textures" / name), np.clip(out, 0, 255).astype(np.uint8)[::-1, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return name, float((alpha > .5).mean())


def main():
    t0 = time.time()
    (GEOM / "textures").mkdir(parents=True, exist_ok=True)
    zs, roi, ok, lo, cell = heights()
    # Nullhoehe: Boden unter der Startposition
    T = np.load(SLAM / "trajectory.npz")["T"]
    i, j = np.floor(T[0, :2, 3] / cell).astype(int) - lo
    z_ref = zs[i, j]
    # Farbe und Klasse je Zelle aus den LiDAR-Voxeln
    m = np.load(CLEAN / "map.npz")
    p, cls, h = m["p"], m["cls"], m["hag"]
    # Hoehe ueber dem endgueltigen Boden; Objektvoxel fuer Verdeckungsmasken merken
    c = np.clip(np.floor(p[:, :2] / cell).astype(int) - lo, 0, np.array(zs.shape) - 1)
    h = p[:, 2] - zs[c[:, 0], c[:, 1]]
    obj = (h > 0.12) & (h < 4)
    np.save(GEOM / "_obj.npy", p[obj])
    (GEOM / "_masks").mkdir(exist_ok=True)
    n = np.bincount(np.ravel_multi_index(tuple(c[obj & (h < 1.5)].T), zs.shape), minlength=zs.size).reshape(zs.shape)
    clear = ~ndimage.binary_dilation(n > 3, iterations=1)     # Zellen ohne Objekt darueber
    Views().vignette()
    g = np.isin(cls, GROUND) & (abs(h) < 0.1) & clear[c[:, 0], c[:, 1]]
    k = np.ravel_multi_index(tuple(np.clip(np.floor(p[g, :2] / cell).astype(int) - lo, 0, np.array(zs.shape) - 1).T), zs.shape)
    gr = np.bincount(k, cls[g] == 9, zs.size).reshape(zs.shape)
    cnt = np.bincount(k, minlength=zs.size).reshape(zs.shape)
    grass = fill((gr / np.maximum(cnt, 1))[..., None], cnt > 0)[..., 0]
    grass = ndimage.gaussian_filter(grass, 1.5) > 0.5
    c = g & m["has_rgb"]
    k = np.ravel_multi_index(tuple(np.clip(np.floor(p[c, :2] / cell).astype(int) - lo, 0, np.array(zs.shape) - 1).T), zs.shape)
    cn = np.bincount(k, minlength=zs.size)
    rgb = np.stack([np.bincount(k, m["rgb"][c, q], zs.size) for q in range(3)], -1) / np.maximum(cn, 1)[:, None]
    low = fill(rgb.reshape(*zs.shape, 3), (cn >= 2).reshape(zs.shape)).astype(np.float32)
    print(f"[{time.time() - t0:.0f} s] Hoehen und Klassen fertig, Bodenbereich {roi.sum() * cell ** 2:.0f} m2, "
          f"davon {(ok & roi).sum() / roi.sum() * 100:.0f} % der Zellen direkt gemessen", flush=True)

    # Kacheln: Kanten liegen exakt auf Rasterpunkten (Zellmitten)
    a, b = np.where(roi)
    i0, j0 = int(a.min()), int(b.min())
    x0, y0 = (i0 + lo[0] + .5) * cell - 0.48, (j0 + lo[1] + .5) * cell - 0.48
    jobs, meta = [], []
    ci, cj = (np.arange(zs.shape[0]) - i0) // STEP, (np.arange(zs.shape[1]) - j0) // STEP
    for ix in range(int(ci[a.max()]) + 1):
        for iy in range(int(cj[b.max()]) + 1):
            t = roi & (ci[:, None] == ix) & (cj[None] == iy)
            if t.sum() > 20:
                jobs.append((ix, iy, x0 + ix * STEP * cell, y0 + iy * STEP * cell, z_ref, lo, cell, low, zs.astype(np.float32)))
                meta.append((ix, iy))
    for x in (GEOM / "textures").glob("ground_*.jpg"):
        x.unlink()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 4))) as ex:
        list(ex.map(object_mask, range(len(Views())), chunksize=8))
        res = list(ex.map(tile_texture, jobs))
    for f in [GEOM / "_obj.npy", *(GEOM / "_masks").glob("*.png")]:
        f.unlink()
    (GEOM / "_masks").rmdir()
    np.savez(GEOM / "ground.npz", z=zs - z_ref, roi=roi, measured=ok, grass=grass, lo=lo, cell=cell, z_ref=z_ref,
             x0=x0, y0=y0, i0=i0, j0=j0, step=STEP, tile=TILE, tiles=np.array(meta), low=low.astype(np.uint8))
    print(f"[{time.time() - t0:.0f} s] {len(res)} Kacheln, Bildanteil " + " ".join(f"{r[1]:.2f}" for r in res))


if __name__ == "__main__":
    main()
