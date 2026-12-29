"""Schritt 2b: Kamera-LiDAR-Kalibrierung aus der Fahrt selbst verfeinern.

Zwei Merkmale muessen im LiDAR-Scan und im Foto an derselben Stelle liegen:
  - Tiefenspruenge (Masten, Baeume, Hauskanten) auf Helligkeitskanten
  - Intensitaetskanten auf dem Boden (Pflaster/Asphalt/Markierung) auf Helligkeitskanten
Aus vielen Bildern ergibt sich je Bildregion, um wie viele Pixel beide gegeneinander verschoben sind. Daran werden
Drehung, Brennweite und Verzeichnung angepasst. Die Einbauposition (tf_static) bleibt praktisch fest: Laesst man sie frei,
wandert sie um 7 cm und die Bodenkanten passen nicht mehr.
Senkrechte Verschiebung naher Objekte wird nicht benutzt, weil Kamera und LiDAR an deren Oberkanten verschiedene Punkte sehen.

Geschaetzt wird auf der einen Haelfte der Bilder, kontrolliert auf der anderen.
Ausgabe: 2_slam/camera_calibration.json
  T_cam_lidar, f, c, k1   gelten fuer die bereits entzerrten Bilder aus Schritt 1 (dort verwendet: mitgelieferte camera_info)
  camera_info_refined     dieselbe Kalibrierung fuer die Rohbilder, im ROS-Format (plumb_bob)
"""
import functools
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
from scipy import ndimage
from scipy.optimize import least_squares

from common import *

WORKERS = int(os.environ.get("WORKERS", 6))
GX, GY = 8, 4                                      # Regionen im Bild
W, H = 1928, 1200
# (Merkmal, Entfernung von, bis, nutzbare Richtungen: 0 = waagrecht dx, 1 = senkrecht dy)
CAT = [("Tiefe", 3, 12, (0,)), ("Tiefe", 12, 30, (0, 1)), ("Tiefe", 30, 90, (0, 1)),
       ("Boden", 3, 6, (0, 1)), ("Boden", 6, 10, (0, 1)), ("Boden", 10, 18, (0, 1))]


def start_model():
    c = load_json(EXTRACT / "calibration.json")
    e = c["tf_static"]["pylon_camera->rslidar"]
    K = np.array(c["K_rectified"])
    return dict(T=se3(Rotation.from_quat(e["q_xyzw"]), e["t"]), f=np.array([K[0, 0], K[1, 1]]), c=np.array([K[0, 2], K[1, 2]]), k1=0.0)


def project(m, p):
    """LiDAR-Punkte -> Pixel im entzerrten Bild (mit Restverzeichnung k1) und Tiefe."""
    q = apply(m["T"], p)
    return camera_pixels(q, m["f"], m["c"], m["k1"]), q[:, 2]


def updated(m, x):
    """x: Drehvektor (Grad), Verschiebung (m), log-Brennweite, k1."""
    return dict(T=se3(Rotation.from_rotvec(np.radians(x[:3])), x[3:6]) @ m["T"], f=m["f"] * np.exp(x[6]), c=m["c"], k1=m["k1"] + x[7])


@functools.lru_cache(1)
def data():
    s = np.load(SLAM / "trajectory.npz")
    return load_json(EXTRACT / "images.json"), Trajectory(s["t"], s["T"]), s["T_ins_lidar"], Scans()


@functools.lru_cache(1000)
def image_edges(k):
    """Normierte Kantenstaerke des Fotos in x- und y-Richtung (8 bit, damit alle Bilder in den Speicher passen)."""
    g = cv2.cvtColor(cv2.imread(str(EXTRACT / "images" / data()[0][k]["file"])), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    out = []
    for ax in (0, 1):
        G = abs(cv2.Sobel(g, cv2.CV_32F, 1 - ax, ax))
        G = np.minimum(G / (cv2.blur(cv2.blur(G, (45, 45)), (45, 45)) + 2), 4)
        out.append((cv2.GaussianBlur(G, (0, 0), 1.5) * 60).astype(np.uint8))
    return out


def one_image(args):
    """Kanten eines Scans suchen und die Fotokanten entlang der Verschiebung aufsummieren."""
    k, m, span = args
    cv2.setNumThreads(1)
    items, traj, X, S = data()
    t = items[k]["t"]
    i = int(np.argmin(abs(S.stamp + 0.043 - t)))
    if abs(S.stamp[i] + 0.043 - t) > 0.08:
        return None
    q, inten, tt = S[i]
    r = np.linalg.norm(q, axis=1)
    o = (r > 2.5) & (r < 90)
    w = deskew(q[o], tt[o], traj, X, np.array([t]))
    r, inten = r[o], inten[o].astype(float)
    hz = apply(traj(np.array([t]))[0], w)[:, 2]
    ground = abs(hz - np.percentile(hz[r < 15], 20)) < 0.35 if (r < 15).sum() > 200 else np.zeros(len(r), bool)
    p = apply(inv(X), w)
    u, z = project(m, p)
    o = (z > 2) & (u > 0).all(1) & (u < [W, H]).all(1)
    u, z, inten, ground = u[o], z[o], inten[o], ground[o]
    # Punktindex im 4-px-Raster (naeherer Punkt gewinnt), Luecken bis 2 Zellen mit dem naechsten Punkt gefuellt
    I = np.full((H // 4, W // 4), -1)
    order = np.argsort(-z)
    I[(u[order, 1] // 4).astype(int), (u[order, 0] // 4).astype(int)] = order
    gap, (a, b) = ndimage.distance_transform_edt(I < 0, return_indices=True)
    I = np.where(gap <= 2, I[a, b], -1)
    out = {}
    for ax in (0, 1):                                      # 0: senkrechte Kanten (dx), 1: waagrechte (dy)
        A, B = (I[:, :-1], I[:, 1:]) if ax == 0 else (I[:-1], I[1:])
        j = (A >= 0) & (B >= 0) & (A != B)
        A, B = A[j], B[j]
        j = np.linalg.norm(u[A] - u[B], axis=1) < 14
        A, B = A[j], B[j]
        near = np.minimum(z[A], z[B])
        mid = (u[A] + u[B]) / 2                            # Kante liegt zwischen den beiden Nachbarpunkten
        kind = dict(Tiefe=abs(z[A] - z[B]) > np.maximum(1.2, .12 * near),
                    Boden=ground[A] & ground[B] & (abs(inten[A] - inten[B]) > 14) & (abs(z[A] - z[B]) < .12 * near))
        G = image_edges(k)[ax]
        cell = np.minimum(mid[:, 0] * GX / W, GX - 1).astype(int) * GY + np.minimum(mid[:, 1] * GY / H, GY - 1).astype(int)
        base = np.round(mid).astype(int)
        for n, (name, z0, z1, axes) in enumerate(CAT):
            s = np.where(kind[name] & (near >= z0) & (near < z1))[0] if ax in axes else []
            if not len(s):
                continue
            x = np.clip(base[s, 0, None] + (span if ax == 0 else 0), 0, W - 1)
            y = np.clip(base[s, 1, None] + (span if ax == 1 else 0), 0, H - 1)
            acc = np.zeros((GX * GY, len(span)))
            np.add.at(acc, cell[s], G[y, x].astype("f4"))
            pos = np.stack([np.bincount(cell[s], v, GX * GY) for v in (mid[s, 0], mid[s, 1], 1 / near[s])], 1)
            out[ax, n] = (acc, np.bincount(cell[s], minlength=GX * GY), pos)
    return out


def field(ex, m, images, reach):
    """Verschiebung je Region, Merkmal und Richtung aus der Summe aller Bilder."""
    span = np.arange(-reach, reach + 1)
    R = [r for r in ex.map(one_image, [(k, m, span) for k in images], chunksize=4) if r]
    rows = []
    for key in sorted({k for r in R for k in r}):
        acc, cnt, pos = (sum(r[key][j] for r in R if key in r) for j in range(3))
        for c in range(GX * GY):
            if cnt[c] < 400:
                continue
            y = ndimage.gaussian_filter1d(acc[c] / cnt[c], 1.5)
            y = y - ndimage.gaussian_filter1d(y, 25)
            j = int(np.argmax(y))
            q = (y[j] - np.median(y)) / (1.4826 * np.median(abs(y - np.median(y))) + 1e-6)
            if j in (0, len(span) - 1) or q < 4:
                continue
            e = .5 * (y[j - 1] - y[j + 1]) / (y[j - 1] - 2 * y[j] + y[j + 1])         # Parabel: Subpixel
            u, v, iz = pos[c] / cnt[c]
            rows.append((*key, u, v, 1 / iz, span[j] + e, q, cnt[c]))
    return np.array(rows)


def fit(m, F):
    """Kalibrierkorrektur, die das gemessene Verschiebungsfeld erklaert."""
    n = (F[:, 2:4] - m["c"]) / m["f"]
    p = apply(inv(m["T"]), np.c_[n, np.ones(len(n))] * F[:, 4:5])              # Stuetzpunkte
    u0 = project(m, p)[0]
    ax, w = F[:, 0].astype(int), np.minimum(np.sqrt(F[:, 7]) / 60, 2)
    sig = np.r_[[5] * 3, [.002] * 3, .1, .05]                  # Vorwissen: Einbauposition auf 2 mm, Rest frei

    def res(x):
        d = project(updated(m, x), p)[0] - u0
        return np.r_[(d[np.arange(len(ax)), ax] - F[:, 5]) / 2 * w, x / sig]
    return least_squares(res, np.zeros(8), loss="soft_l1", x_scale=sig).x


def stats(F):
    out = []
    for name in ("Tiefe", "Boden"):
        for ax, d in enumerate(("dx", "dy")):
            s = (F[:, 0] == ax) & np.isin(F[:, 1], [n for n, c in enumerate(CAT) if c[0] == name])
            if s.any():
                out.append(f"{name} {d} {np.median(abs(F[s, 5])):.1f}/{np.percentile(abs(F[s, 5]), 90):.1f}")
    return f"|Versatz| Median/90 % in px: {', '.join(out)}  ({len(F)} Messungen)"


def show(F):
    for ax, name in enumerate(("dx (waagrechter Versatz)", "dy (senkrechter Versatz)")):
        g = np.full((GY, GX), np.nan)
        for x in range(GX):
            for y in range(GY):
                s = (F[:, 0] == ax) & (F[:, 2] // (W / GX) == x) & (F[:, 3] // (H / GY) == y)
                if s.any():
                    g[y, x] = np.average(F[s, 5], weights=F[s, 7])
        print("  " + name)
        for r in g[np.isfinite(g).any(1)]:
            print("    " + " ".join("   . " if np.isnan(v) else f"{v:5.1f}" for v in r))


def raw_camera_info(m):
    """Verfeinerte Kalibrierung auf das Rohbild umrechnen: plumb_bob-Modell an die Abbildungskette anpassen."""
    c = load_json(EXTRACT / "calibration.json")
    K, D, Kr = np.array(c["K_raw"]), np.array(c["distortion"]), np.array(c["K_rectified"])
    x, y = np.meshgrid(np.linspace(-1.0, 1.0, 41), np.linspace(-.62, .62, 25))
    n = np.c_[x.ravel(), y.ravel(), np.ones(x.size)]
    u = camera_pixels(n, m["f"], m["c"], m["k1"])                              # Strahl -> entzerrtes Bild
    q = np.c_[(u - Kr[[0, 1], [2, 2]]) / Kr[[0, 1], [0, 1]], np.ones(len(u))]
    raw = cv2.projectPoints(q, np.zeros(3), np.zeros(3), K, D)[0][:, 0]        # -> Rohbild
    s = (raw > 0).all(1) & (raw < [W, H]).all(1)

    def model(x):
        A = np.array([[x[0], 0, x[2]], [0, x[1], x[3]], [0, 0, 1]])
        return cv2.projectPoints(n[s], np.zeros(3), np.zeros(3), A, x[4:9])[0][:, 0]
    r = least_squares(lambda x: (model(x) - raw[s]).ravel(), np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], D], x_scale=np.r_[[1000] * 4, [.1] * 5])
    x = r.x
    return dict(distortion_model="plumb_bob", K=[[x[0], 0, x[2]], [0, x[1], x[3]], [0, 0, 1]], D=x[4:9],
                max_deviation_px=float(np.linalg.norm(model(x) - raw[s], axis=1).max()))


def main():
    t0 = time.time()
    n = len(load_json(EXTRACT / "images.json"))
    train, test = np.arange(0, n, 2), np.arange(1, n, 2)       # aufeinanderfolgende Bilder liegen 0,25 s auseinander
    a = m = start_model()
    with ProcessPoolExecutor(WORKERS) as ex:
        F0 = field(ex, m, test, 60)
        print("Mitgelieferte Kalibrierung:", stats(F0))
        show(F0)
        for it in range(4):
            x = fit(m, field(ex, m, train, 60 if it == 0 else 25))
            m = updated(m, x)
            print(f"Runde {it + 1}: Drehung {np.linalg.norm(x[:3]):.3f} Grad, Brennweite {np.expm1(x[6]) * 100:+.2f} %, k1 {x[7]:+.4f}", flush=True)
        F1 = field(ex, m, test, 25)
        F1w = field(ex, m, test, 60)
    print("Neue Kalibrierung, unabhaengige Bilder:", stats(F1w))
    show(F1)
    d = m["T"] @ inv(a["T"])
    rot = Rotation.from_matrix(d[:3, :3]).as_rotvec(degrees=True)
    info = raw_camera_info(m)
    print(f"Drehung im Kamerarahmen (x rechts, y unten, z voraus): {rot.round(2).tolist()} Grad, gesamt {np.linalg.norm(rot):.2f} Grad; "
          f"Brennweite {(m['f'][0] / a['f'][0] - 1) * 100:+.1f} %; k1 {m['k1']:+.4f}")
    print(f"Als camera_info: fx {info['K'][0][0]:.1f}, fy {info['K'][1][1]:.1f}, cx {info['K'][0][2]:.1f}, cy {info['K'][1][2]:.1f}, "
          f"D {np.round(info['D'], 4).tolist()} (Umrechnung auf {info['max_deviation_px']:.2f} px genau)")
    med = lambda F, ax: float(np.median(abs(F[F[:, 0] == ax, 5])))
    save_json(SLAM / "camera_calibration.json", dict(
        T_cam_lidar=m["T"], f=m["f"], c=m["c"], k1=m["k1"], change_rotvec_deg=rot,
        tf_pylon_camera_to_rslidar=dict(t=m["T"][:3, 3], q_xyzw=Rotation.from_matrix(m["T"][:3, :3]).as_quat()),
        camera_info_refined=info,
        holdout_median_offset_px=dict(before=dict(dx=med(F0, 0), dy=med(F0, 1)), after=dict(dx=med(F1w, 0), dy=med(F1w, 1)))))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
