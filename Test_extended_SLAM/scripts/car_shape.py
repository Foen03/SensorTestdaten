"""Form eines geparkten Autos aus LiDAR-Rohpunkten (benutzt von 4e_cars.py).

Alle Rechnungen laufen im Rahmen des Autos: x nach vorn, y nach links, z senkrecht zum Boden (das Auto steht auf dem
Gefaelle), Ursprung am Boden unter der Mitte. z ist damit ueberall die Hoehe ueber dem Boden.
"""
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy import ndimage, sparse
from scipy.spatial import cKDTree
from scipy.special import erf

from common import *

VOX, TRUNC = 0.02, 0.07                 # Gitterweite; Reichweite einer Messung vor und hinter der Flaeche
PAD, PAD_X, UP = 0.30, 0.90, 0.35       # Rand um das Rechteck des Autos: seitlich (Spiegel), laengs, oben (Reling)
# Glaettungsstufen: Breite in Gitterzellen und wie hoch Einzelheiten dieser Groesse an einem Auto ueblicherweise sind (m)
SCALES = ((12, .04), (8, .015), (5, .008), (3, .005), (1.8, .0035), (1.1, .0025), (0.7, .002))
SPACING = 0.17                          # m, Weg zwischen zwei Scans
FACES = 12000                           # Dreiecke je Auto
CROWN = 0.03                            # m, so viel liegt die Dachmitte ueber den Dachkanten
LOW = 1.6                               # m; die Hoehe aus Schritt 4c ist oft zu klein, bis hier zaehlen Punkte immer
# Dachlinie eines ueblichen Autos: Lage vom Heck (0) bis zur Front (1) und Anteil der Hoehe
ROOF = np.array([(0, .60), (.012, .74), (.03, .86), (.07, .945), (.14, .985), (.25, 1), (.45, 1), (.58, .96), (.66, .86),
                 (.74, .70), (.80, .655), (.93, .60), (.985, .52), (1, .42)])


def frame(c):
    """Drehung und Ursprung des Autos: Punkt in der Karte = R @ p + t."""
    return np.array(c["rot"]), np.array([c["x"], c["y"], c["z"]])


def moved(c, dx=0., dy=0., turn=0.):
    """Rahmen des Autos verschieben und um die Hochachse drehen."""
    R, t = frame(c)
    t = t + R @ [dx, dy, 0]
    R = R @ Rotation.from_rotvec([0, 0, turn]).as_matrix()
    return dict(c, x=float(t[0]), y=float(t[1]), z=float(t[2]), rot=R.tolist(), yaw=float(np.arctan2(R[1, 0], R[0, 0])))


def half(c):
    return np.array([c["length"], c["width"]]) / 2


def belt(c):
    """Hoehe der Guertellinie, ab der die Kabine beginnt."""
    return min(0.64 * c["height"], 0.98 if c["height"] < 2 else 1.15)


def roofline(c, q):
    """Hoehe und Dachlinie aus den Rohpunkten q.

    Der LiDAR sitzt tiefer als die Daecher und sieht nur deren Kanten. Je 10 cm Laenge zaehlt deshalb der oberste dichte Rand
    der Punkte. Die Linie eines ueblichen Autos wird so weit verbogen, wie es genug Punkte verlangen.
    """
    L = c["length"]
    n = int(round(L / .1)) + 1
    s, e = np.linspace(0, 1, n), np.arange(.5, max(c["height"], LOW) + UP + .02, .02)
    k = (abs(q[:, 1]) < .42 * c["width"]) & (q[:, 2] > .5) & (abs(q[:, 0]) < L / 2)              # ohne Spiegel
    h = np.histogram2d((q[k, 0] / L + .5) * (n - 1), q[k, 2], [np.arange(n + 1) - .5, e])[0]
    h = ndimage.gaussian_filter1d(h, 1., axis=1)
    top, num = np.zeros((2, n))
    for i in np.flatnonzero(h.max(1) > .5):
        a = max(np.flatnonzero(h[i] > max(.10 * h[i].max(), .5)).max() - 9, 0)                  # oberste 20 cm ohne Streupunkte
        band = h[i, a:a + 10]
        top[i], num[i] = e[a + np.flatnonzero(band > .5 * band.max()).max() + 1], band.sum()
    roof = np.sort(top[(s > .15) & (s < .60) & (num > 20)])
    H = float(np.clip(roof[-(len(roof) // 3 + 1):].mean() + CROWN, 1.25, 2.9)) if len(roof) >= 4 else c["height"]
    usual = np.interp(s, ROOF[:, 0], ROOF[:, 1]) * H
    use = (num > 0) & (abs(top - usual) < .45)
    if not use.any():
        return dict(c, height=H, roof=usual.tolist())
    # Gauss-Prozess: Abweichung vom Ueblichen, auf 40 cm verwandt; wenige Punkte und Ausreisser zaehlen wenig
    x, y = s[use] * L, (top + CROWN - usual)[use]
    K = (.12 if H < 2 else .30) ** 2 * np.exp(-((s[:, None] * L - x) / .40) ** 2 / 2)
    noise, w = .02 ** 2 + .06 / num[use], np.ones(len(x))
    for _ in range(4):
        a = np.linalg.solve(K[use] + np.diag(noise * w), y)
        w = 1 + ((K[use] @ a - y) / .06) ** 2
    return dict(c, height=H, roof=np.minimum(usual + K @ a, H).tolist())


# --------------------------------------------------------------------------- Strahlen und Flaechen
def scene(p, f):
    sc = EmbreeScene()
    TriangleMesh(sc, np.ascontiguousarray(p, "f4"), np.ascontiguousarray(f, "i4"))
    return sc


def cast(sc, o, d):
    h = sc.run(np.ascontiguousarray(o, "f4"), np.ascontiguousarray(d, "f4"), query="INTERSECT", output=True)
    return np.where(h["primID"] >= 0, h["tfar"], np.inf)


def sample(p, f, step=0.012):
    """Punkte gleichmaessig auf den Dreiecken; Rueckgabe Punkte und Dreiecksnummern."""
    a, b, c = p[f].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    n = np.maximum(1, (area / step ** 2).astype(int))
    k = np.repeat(np.arange(len(f)), n)
    g = np.random.default_rng(0).random((len(k), 2))
    s = np.sqrt(g[:, :1])
    return a[k] * (1 - s) + b[k] * s * (1 - g[:, 1:]) + c[k] * s * g[:, 1:], k


def compact(p, f):
    u, k = np.unique(f, return_inverse=True)
    return p[u], k.reshape(f.shape)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def vertex_normals(p, f):
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    out = np.zeros_like(p)
    for a in range(3):
        np.add.at(out, f[:, a], n)
    return unit(out)


def calm_normals(p, f, rounds=12):
    """Normalen ueber die Nachbarn gemittelt: Richtung der Flaeche ohne ihre kleinen Dellen."""
    i = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]
    A = sparse.coo_matrix((np.ones(2 * len(i)), (np.r_[i[:, 0], i[:, 1]], np.r_[i[:, 1], i[:, 0]])), (len(p),) * 2).tocsr()
    A = A + sparse.identity(len(p))
    N = vertex_normals(p, f)
    for _ in range(rounds):
        N = unit(A @ N)
    return N


def cut(p, f, s):
    """Dreiecke an der Linie s = 0 teilen (s je Punkt). Rueckgabe: Punkte, Dreiecke und ob sie auf der Seite s > 0 liegen."""
    s = np.where(abs(s) < 1e-6, 1e-6, s)
    n = (s[f] > 0).sum(1)
    mixed = (n == 1) | (n == 2)
    g, one = f[mixed], n[mixed] == 1
    k = ((s[g] > 0) == one[:, None]).argmax(1)            # die Ecke, die allein auf ihrer Seite liegt
    a, b, c = (g[np.arange(len(g)), (k + j) % 3] for j in range(3))
    e, i = np.unique(np.sort(np.r_[np.c_[a, b], np.c_[a, c]], 1), axis=0, return_inverse=True)
    t = (s[e[:, 0]] / (s[e[:, 0]] - s[e[:, 1]])).clip(.05, .95)[:, None]
    ab, ac = np.split(i.ravel() + len(p), 2)
    new = np.r_[np.c_[a, ab, ac], np.c_[ab, b, c], np.c_[ab, c, ac]]
    return np.r_[p, p[e[:, 0]] * (1 - t) + p[e[:, 1]] * t], np.r_[f[~mixed], new], np.r_[n[~mixed] == 3, one, ~one, ~one]


# --------------------------------------------------------------------------- Vorgabe
def screens(x, z, line):
    """Front- und Heckscheibe auf der Dachlinie: von der Dachkante bis zum Knick an der Haube, ohne Knick bis zur Guertellinie.

    Rueckgabe je Abschnitt zwischen zwei Stuetzstellen.
    """
    out = np.zeros(len(x) - 1, bool)
    for order in (np.arange(len(x)), np.arange(len(x))[::-1]):
        h = z[order]
        a = np.flatnonzero(h > .95 * h.max())[-1]
        b = a + max(int(np.argmax(np.r_[h[a:], 0] < line + .04)) - 1, 0)
        k = order[a:b + 1]
        dip = np.interp(abs(x[k] - x[k[0]]), [0, max(abs(x[k[-1]] - x[k[0]]), 1e-6)], [z[k[0]], z[k[-1]]]) - z[k]
        if dip.max() > .03:
            k = k[:dip.argmax() + 1]
        out[min(k[0], k[-1]):max(k[0], k[-1])] = True
    return out


def loft(c):
    """Einfaches Auto aus Rechteck und Dachlinie. Dient als Vorgabe, wo es keine Messung gibt.

    Rueckgabe: Punkte, Lackflaechen, Glasflaechen.
    """
    L, W, H = c["length"], c["width"], c["height"]
    r = np.array(c["roof"])
    t = np.unique(np.r_[0, .012, .03, .048, np.linspace(.07, .93, 34), .965, .988, 1])
    roof = np.interp(t, np.linspace(0, 1, len(r)), r)
    line = belt(c)
    end = np.minimum(t, 1 - t) * L
    wide = W / 2 * (1 - .20 * np.exp(-end / .10) - .05 * np.exp(-end / .45))      # gerundete Ecken
    low = .20 + .16 * np.exp(-end / .16)
    rings = []
    for x, h, w, zl in zip((t - .5) * L, roof, wide, low):
        zb = min(line, h - .05)
        in_ = .15 * W * np.clip((h - zb) / .55, 0, 1)         # Einzug der Seitenscheiben
        y = [0, w * .85, w, w, w - .015, w - .55 * in_ - .02, w - in_ - .06, (w - in_) * .72, 0]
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
    up = roof[i] > line + .22
    side = np.isin(j, [4, 5, m - 6, m - 5]) & (t[i] * L > .45)                                  # hinten bleibt eine Dachsaeule stehen
    top = np.isin(j, [7, 8]) | (np.isin(j, [6, 9]) & (t[i] > .5))                               # Heckscheibe schmaler als die Frontscheibe
    pillar = np.isin(i, [np.argmin(abs(t - q)) for q in (.30, .50)])
    glass = (side & up & ~pillar) | (top & screens(t * L, roof, line)[i])
    last = (n - 1) * m
    caps = [[0, q + 1, q] for q in range(1, m - 1)] + [[last, last + q, last + q + 1] for q in range(1, m - 1)]
    tri = lambda q: np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]

    def outward(fc):
        v = p[fc]
        nn = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        flip = (nn * (v.mean(1) - [0, 0, .5 * H])).sum(1) < 0
        fc = fc.copy()
        fc[flip] = fc[flip][:, ::-1]
        return fc
    return p, outward(np.r_[tri(f[~glass]), np.array(caps)]), outward(tri(f[glass])) if glass.any() else np.zeros((0, 3), int)


# --------------------------------------------------------------------------- Distanzfeld
def smooth(a, s):
    """Gauss-Filter; grobe Stufen auf halber Aufloesung (gleiches Ergebnis, ein Achtel der Zellen)."""
    if s < 2.5:
        return ndimage.gaussian_filter(a, s, truncate=3)
    n = np.array(a.shape) // 2
    b = a.reshape(n[0], 2, n[1], 2, n[2], 2).mean((1, 3, 5))
    b = ndimage.gaussian_filter(b, s / 2, truncate=3)
    i = [((np.arange(2 * m) - .5) / 2).clip(0, m - 1) for m in n]
    for axis, x in enumerate(i):                          # linear auf das feine Gitter zurueck
        j = np.minimum(x.astype(int), n[axis] - 2)
        w = (x - j).astype("f4").reshape([-1 if k == axis else 1 for k in range(3)])
        b = np.take(b, j, axis) * (1 - w) + np.take(b, j + 1, axis) * w
    return b


class Field:
    """Abstand zur Oberflaeche auf einem Gitter um das Auto: Vorgabe plus Korrektur aus den Messungen."""

    def __init__(self, c):
        p, fp, fg = loft(c)
        f = np.vstack((fp, fg))
        self.model, self.c = (p, f), c
        H = half(c)
        up = np.r_[H + PAD, c["height"] + UP]
        self.n = np.ceil(np.r_[2 * up[:2], up[2] + .02] / VOX / 2).astype(int) * 2
        self.lo = np.r_[-VOX * (self.n[:2] - 1) / 2, -.02]                                      # Gitter symmetrisch zu y = 0
        g = [self.lo[k] + VOX * (.5 + 2 * np.arange(self.n[k] // 2)) for k in range(3)]         # 4-cm-Gitter fuer die Vorgabe
        G = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
        s, tri = sample(p, f, .02)
        dist, near = cKDTree(s).query(G, distance_upper_bound=.40)
        self.window = np.r_[tri >= len(fp), False][near].reshape(self.n // 2)                   # naechste Flaeche ist eine Scheibe
        sc, inside = scene(p, f), np.ones(len(G), bool)
        for v in ([0, 0, 1], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]):
            w = np.flatnonzero(inside)
            inside[w] = np.isfinite(cast(sc, G[w], np.tile(np.array([v], "f4"), (len(w), 1))))
        dist = np.minimum(dist, .40)
        coarse = np.where(inside, -dist, dist).reshape(self.n // 2)
        i = [(np.arange(m) - .5) / 2 for m in self.n]
        self.prior = ndimage.map_coordinates(ndimage.gaussian_filter(coarse, .7), np.meshgrid(*i, indexing="ij"), order=1, mode="nearest").astype("f4")
        self.F = self.prior
        size = int(self.n.prod())
        self.free, self.through, self.share, self.scans = np.zeros(size), np.zeros(size), 1., np.ones(size)
        self.trust = np.zeros(self.n, "f4")

    # --- Zugriff
    def look(self, a, x):
        return ndimage.map_coordinates(a, ((x - self.lo) / VOX).T, order=1, mode="nearest")

    def cells(self, x):
        i = np.floor((x - self.lo) / VOX + .5).astype(int)
        ok = ((i >= 0) & (i < self.n)).all(1)
        return np.ravel_multi_index(i[ok].T, self.n), ok

    def slope(self, x):
        """Gradient des Felds: zeigt nach aussen und hat die Laenge 1, wo das Feld echte Abstaende enthaelt."""
        F = ndimage.gaussian_filter(self.F, 1.5).ravel()
        i = ((x - self.lo) / VOX).round().astype(int).clip(1, self.n - 2)
        j, step = np.ravel_multi_index(i.T, self.n), (int(self.n[1] * self.n[2]), int(self.n[2]), 1)
        return np.stack([F[j + d] - F[j - d] for d in step], 1) / (2 * VOX)

    # --- Messungen eintragen
    def count_scans(self, q, scan):
        """Wie viele verschiedene Scans haben die Umgebung (8 cm) jeder Zelle getroffen?"""
        i = np.floor((q - self.lo) / VOX + .5).astype(int)
        i = i[((i >= 0) & (i < self.n)).all(1)] // 4
        k = ((q - self.lo) / VOX + .5 >= 0).all(1) & ((q - self.lo) / VOX + .5 < self.n).all(1)
        m = self.n // 4 + 1
        key = np.unique(np.ravel_multi_index(i.T, m) * (int(scan.max()) + 1) + scan[k])
        n = np.bincount(key // (int(scan.max()) + 1), minlength=int(m.prod())).reshape(m)
        a, b, c = (np.arange(v) // 4 for v in self.n)
        self.scans = np.maximum(n[a][:, b][:, :, c], 1).ravel().astype(float)

    def fuse(self, q, o, scale):
        """Jeder Treffer traegt entlang seines Strahls den Abstand zur Flaeche ein.

        Treffer weit neben der bisherigen Flaeche (scale in m) zaehlen kaum. Wie weit "weit" ist, haengt vom oertlichen
        Rauschen ab: Schwarzer Lack wirft so wenig Licht zurueck, dass die Punkte um 10 cm statt um 2 cm streuen.
        """
        size = int(self.n.prod())
        d = q - o
        r = np.linalg.norm(d, axis=1)
        d /= r[:, None]
        g = self.slope(q)
        cos = -(unit(g) * d).sum(1)
        front = np.clip(1 + cos / .15, 0, 1)              # von innen getroffen (Dachhimmel hinter der Scheibe): zaehlt nicht
        cos = np.maximum(cos, 0)
        e = self.look(self.F, q)
        # Liegen die Treffer in zwei Lagen, ist das Feld dazwischen fast flach: durch die Steigung teilen gibt echte Abstaende
        far = e / np.clip(2.5 * np.linalg.norm(g, axis=1), .25, 1)
        j, ok = self.cells(q)
        blur = lambda v: smooth(np.bincount(j, v[ok], size).reshape(self.n).astype("f4"), 3)
        near = (abs(far) < .25).astype(float)
        m0, m1, m2 = blur(near), blur(near * far), blur(near * far ** 2)
        m0 = np.maximum(m0, 1e-6)
        self.noise = np.sqrt(np.maximum(m2 / m0 - (m1 / m0) ** 2, 0) + .006 ** 2)               # Streuung um den oertlichen Mittelwert
        rough = self.look(self.noise, q)
        wide = np.maximum(scale, .7 * rough)
        w = front * np.maximum(cos, .05) / (1 + (r / 15) ** 2) / (1 + (e / wide) ** 2) * np.clip((r - 2.5) / 2, 0, 1)
        k = w > 0
        q, d, cos, w = q[k], d[k], cos[k], w[k]
        self.num, self.sq, self.den, self.cnt = (np.zeros(size) for _ in range(4))
        for a in np.arange(-TRUNC, TRUNC + 1e-6, VOX * .6):
            j, ok = self.cells(q + d * a)
            v = (-a * np.maximum(cos, .25))[ok]
            self.num += np.bincount(j, w[ok] * v, size)
            self.sq += np.bincount(j, w[ok] * v * v, size)
            self.den += np.bincount(j, w[ok], size)
            self.cnt += np.bincount(j, minlength=size)

    def carve(self, rays):
        """Zaehlt je Zelle die Strahlen, die ungehindert hindurchgehen. rays: (Ziel, Ursprung, Abstand vor dem Ziel)."""
        free, glass = np.zeros((2, int(self.n.prod())))
        for q, o, cut in rays:
            d = q - o
            r = np.linalg.norm(d, axis=1)
            d = d / r[:, None]
            dd = np.where(abs(d) < 1e-9, 1e-9, d)
            a, b = (self.lo - o) / dd, (self.lo + VOX * (self.n - 1) - o) / dd
            t0, t1 = np.maximum(np.minimum(a, b).max(1), 0), np.minimum(np.maximum(a, b).min(1), r - cut)
            k = t1 > t0
            o, d, t0, t1 = o[k], d[k], t0[k], t1[k]
            deep, seen = np.zeros(len(o)), []
            for s in np.arange(0, 6.5, 1.25 * VOX):
                on = np.flatnonzero(t0 + s < t1)
                if not len(on):
                    break
                j, ok = self.cells(o[on] + d[on] * (t0[on] + s)[:, None])
                on = on[ok]
                deep[on] = np.minimum(deep[on], self.prior.ravel()[j])
                seen.append((on, j))
            for on, j in seen:                            # tief durch das Modell heisst: durch die Scheiben
                clear = deep[on] > -.12
                free += np.bincount(j[clear], minlength=len(free))
                glass += np.bincount(j[~clear], minlength=len(free))
        self.free, self.through = free, glass

    # --- Loesung
    def solve(self):
        """Vorgabe plus Korrektur. Die Korrektur wird oertlich so weit geglaettet, bis sie genau genug ist."""
        prior = self.prior.ravel()
        D = np.where(self.den > 0, self.num / np.maximum(self.den, 1e-12), 0)
        var = np.where(self.den > 0, self.sq / np.maximum(self.den, 1e-12), 0) - D ** 2
        ok = (self.cnt >= 2) & (abs(D) < .85 * TRUNC)
        var = np.maximum(var, np.where(self.noise.ravel() > .04, self.noise.ravel() ** 2, 0))  # TSDF schneidet starkes Rauschen ab
        prec = np.where(ok, self.cnt / (var + .012 ** 2), 0)
        prec = np.minimum(prec, 1 / .002 ** 2)
        blur = lambda a: ndimage.gaussian_filter(a.reshape(self.n).astype("f4"), 1.5).ravel()
        t = blur(self.through)
        hits = self.share * blur(self.cnt)
        self.glass = t / (t + .6 * hits + .5)             # Anteil der Strahlen, die hier hindurchgehen
        self.evidence = t + hits
        prec *= np.clip(1.5 - 5 * self.glass, .01, 1)     # Scheiben: Rahmen zaehlt, nicht die Streutreffer
        E = np.where(ok, D - prior, 0)
        # freie Sicht: Viele Strahlen gehen hindurch, einzelne Treffer sind dann Reste von Kanten (halb Auto, halb Hintergrund)
        # Dafuer, dass das Modell aussen stimmt, genuegt ein Strahl; zum Wegschneiden muessen es vier sein
        gap = (self.free >= np.maximum(np.where(prior < .025, 4, 1), 3 * self.share * self.cnt)) & ((self.cnt < 2) | (D < .03))
        prec[gap], E[gap] = np.minimum(self.free[gap], 12) / .05 ** 2, np.maximum(.025 - prior[gap], 0)
        scans = np.where(gap, 4, self.scans).reshape(self.n).astype("f4")
        prec, E = prec.reshape(self.n).astype("f4"), E.reshape(self.n).astype("f4")
        # gemeinsamer Fehler je Scan: bei gutem Signal gut die Haelfte der Streuung, bei schwarzem Lack und Scheiben mehr
        shared = self.noise * (.6 + 15 * np.clip(self.noise - .035, 0, .06))
        out, last, known = np.zeros(self.n, "f4"), 0., (prec > 0).astype("f4")
        for s, height in SCALES:
            g, e = smooth(prec, s), smooth(prec * E, s)
            e = e / np.maximum(g, 1e-12)
            # Fehler des Mittels: Rauschen der Punkte (entlang der Normalen sind es immer dieselben Strahlen) und der
            # gemeinsame Fehler je Scan, der auch bei vielen Punkten nicht kleiner wird
            points = (2 * np.pi) ** 1.5 * s ** 3 * g / np.clip(2.5 * s, 1, 7)
            passes = smooth(prec * scans, s) / np.maximum(g, 1e-12) * (1 + s * VOX / SPACING)
            error = 1 / np.maximum(points, 1e-9) + shared ** 2 / np.maximum(passes, 1e-3)
            near = smooth(known, s) / erf(TRUNC / VOX / s / 2 ** .5)                            # Anteil gemessener Flaeche im Umkreis
            near = np.minimum(1.25 * near / (near + .1), 1)
            use = near * height ** 2 / (height ** 2 + error)                                    # nur so viel, wie der Messung zu trauen ist
            out += use * (e - last)
            last = e
            if s == 3:
                self.quality = use
        self.F = self.prior + out
        self.measured = (prec > 0) & (ok & ~gap).reshape(self.n)

    def align(self, q, o, block, rounds=2):
        """Jeden Zeitblock mit Verschiebung und Gierwinkel an die gemeinsame Flaeche legen."""
        rng = np.random.default_rng(0)
        q, o = q.copy(), o.copy()
        g = np.stack(np.gradient(self.F, VOX), -1)
        order = np.argsort(block, kind="stable")
        parts = np.split(order, np.flatnonzero(np.diff(block[order])) + 1)
        for _ in range(rounds):
            for w in parts:
                if len(w) < 300:
                    continue
                u = w if len(w) < 15000 else rng.choice(w, 15000, False)
                e = self.look(self.F, q[u])
                N = np.stack([self.look(g[..., a], q[u]) for a in range(3)], -1)
                ok = (abs(e) < .05) & (np.linalg.norm(N, axis=1) > .3)
                if ok.sum() < 200:
                    continue
                x, N, e = q[u][ok], N[ok], e[ok]
                J = np.c_[N, x[:, 0] * N[:, 1] - x[:, 1] * N[:, 0]]
                h = 1 / (1 + (e / .02) ** 2)
                D = np.linalg.solve(J.T @ (J * h[:, None]) + np.diag([1, 1, 1, 4.]) * 40, -J.T @ (h * e))
                Rz = Rotation.from_rotvec([0, 0, D[3]]).as_matrix()
                q[w], o[w] = q[w] @ Rz.T + D[:3], o[w] @ Rz.T + D[:3]
        return q, o

    # --- Symmetrie
    def symmetry(self):
        """Symmetrieebene des Autos: Gierwinkel (rad), Querversatz (m) und Breite, dazu die Zahl vergleichbarer Zellen.

        Gesucht ist die Ebene, an der gespiegelt die gemessene Flaeche am besten auf sich selbst passt. Aussagekraeftig
        sind nur Flaechen, die nach links oder rechts geneigt sind (Seiten, Ecken, Scheiben).
        """
        i = np.argwhere(self.measured & (abs(self.F) < .6 * VOX))
        x = self.lo + VOX * i
        n = unit(self.slope(x))
        x = x - n * self.F[tuple(i.T)][:, None]
        k = (abs(n[:, 1]) > .15) & (x[:, 2] > .25)
        x, w = x[k], abs(n[k, 1])
        if len(x) > 6000:
            s = np.random.default_rng(0).permutation(len(x))[:6000]
            x, w = x[s], w[s]
        near = ndimage.maximum_filter(self.measured, 5)
        val = np.where(near, np.clip(self.F, -.06, .06), np.where(self.free.reshape(self.n) >= 3, .06, np.nan))
        best = np.full((21, 31), np.inf)
        turn, shift = np.radians(np.linspace(-2.5, 2.5, 21)), np.linspace(-.15, .15, 31)
        num = np.zeros(best.shape)
        for a, phi in enumerate(turn):
            c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
            for b, y0 in enumerate(shift):                # Spiegelung an der Geraden durch (0, y0) mit Richtung phi
                m = np.c_[c2 * x[:, 0] + s2 * (x[:, 1] - y0), s2 * x[:, 0] - c2 * (x[:, 1] - y0) + y0, x[:, 2]]
                j, ok = self.cells(m)
                v = val.ravel()[j]
                g = np.isfinite(v)
                num[a, b] = w[ok][g].sum()
                best[a, b] = (w[ok][g] * v[g] ** 2).sum() / max(num[a, b], 1e-9)
        # wenig vergleichbare Flaeche: naeher am Rechteck aus Schritt 4c bleiben
        cost = np.where(num > 250, best, np.nan)
        cost = cost + .5 * .02 ** 2 * ((np.degrees(turn)[:, None] / 2.5) ** 2 + (shift[None] / .15) ** 2) * np.maximum(1000 / np.maximum(num, 1), 1)
        if not np.isfinite(cost).any():
            return 0., 0., self.c["width"], 0.
        a, b = np.unravel_index(np.nanargmin(cost), cost.shape)
        if a in (0, len(turn) - 1) or b in (0, len(shift) - 1):                                # Rand des Suchbereichs: nicht glaubhaft
            return 0., 0., self.c["width"], 0.
        phi, y0 = turn[a], shift[b]
        # Breite: Abstand der gemessenen Seitenflaechen von der Ebene; die Kotfluegel stehen weiter vor als die Tueren
        R = np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])
        y = (R @ (x[:, :2] - [0, y0]).T)[1]
        s = (w > .8) & (abs(x[:, 0]) < .42 * self.c["length"]) & (x[:, 2] > .35) & (x[:, 2] < belt(self.c) - .05)
        side = {v: np.percentile(abs(y[s & (np.sign(y) == v)]), 95) for v in (1, -1) if (s & (np.sign(y) == v)).sum() > 100}
        if not side:
            return float(phi), float(y0), self.c["width"], float(num[a, b])
        width = 2 * np.mean(list(side.values()))
        least = 1.85 if self.c["height"] > 1.78 else 1.65                                       # Transporter sind breiter
        if len(side) == 1 and width < least:              # nur eine Seite gesehen: Sie bleibt, wo sie ist, die andere rueckt nach aussen
            y0 += next(iter(side)) * (width - least) / 2
            width = least
        return float(phi), float(y0), float(np.clip(width, 1.55, 2.15)), float(num[a, b])

    def mirror(self):
        """Wo die andere Seite besser gemessen ist, dient ihr Spiegelbild als Vorgabe."""
        q = smooth(self.quality, 2.5)
        w = np.clip(.5 + (q - q[:, ::-1]) / .3, 0, 1)
        self.prior = self.prior * w + self.F[:, ::-1] * (1 - w)

    def calm(self):
        """Kaum gemessene Stellen glaetten. Dort zaehlen nur Formen ab etwa 20 cm, sonst machen einzelne Punkte Dellen und Zacken."""
        def cover(a, s):
            """Anteil bekannter Flaeche im Umkreis von s Zellen. Die andere Seite ist gespiegelt und zaehlt deshalb mit."""
            v = smooth(a.astype("f4"), s) / erf(TRUNC / VOX / s / 2 ** .5)
            return np.maximum(v, v[:, ::-1])
        # Schwarzer Lack liefert manchmal zwei Lagen von Treffern. Dazwischen ist das Feld fast flach, dann zaehlt die aeussere
        g = np.gradient(ndimage.gaussian_filter(self.F, 1.5), VOX)
        flat = ndimage.gaussian_filter(np.clip(2.25 - 5 * np.sqrt(sum(a * a for a in g)), 0, 1), 1.)
        self.F = self.F - .02 * flat * np.clip(2 - abs(self.F) / .04, 0, 1)
        hit = self.measured & (self.scans.reshape(self.n) >= 3)
        self.trust = np.clip((cover(hit, 4) - .15) / .25, 0, 1)
        t = np.clip((cover(hit | (self.through.reshape(self.n) > 3), 6) - .25) / .35, 0, 1)
        self.F = self.F * t + smooth(self.F, 5) * (1 - t)

    # --- Netz
    def surface(self, wells):
        """Nullflaeche des Felds, Radkaesten ausgeschnitten, auf FACES Dreiecke vereinfacht."""
        import pyvista as pv
        F = self.F.copy()
        x, y, z = (self.lo[k] + VOX * np.arange(self.n[k]) for k in range(3))
        for w, depth in wells:
            rad = np.hypot(x[:, None] - w["x"], z[None] - w["z"]) - (w["r"] + .025)
            rad = np.where((z[None] < w["z"]) & (abs(x[:, None] - w["x"]) < w["r"] + .025), np.minimum(rad, -.02), rad)
            F = np.maximum(F, -np.maximum(rad[:, None, :], (depth - y * w["side"])[None, :, None]))
        g = pv.ImageData(dimensions=self.n, spacing=(VOX,) * 3, origin=self.lo)
        g["d"] = F.ravel(order="F")
        m = g.contour([0.], scalars="d").triangulate()
        p, f = np.asarray(m.points), np.asarray(m.faces).reshape(-1, 4)[:, 1:]
        A = sparse.coo_matrix((np.ones(2 * len(f)), (f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel())), (len(p),) * 2)
        lab = sparse.csgraph.connected_components(A, directed=False)[1][f[:, 0]]
        size = np.bincount(lab)
        p, f = compact(p, f[size[lab] > max(.02 * size.max(), 100)])                          # lose Splitter weglassen
        m = pv.PolyData(p, np.c_[np.full(len(f), 3), f].ravel()).smooth_taubin(n_iter=10, pass_band=.15)
        if m.n_cells > FACES:
            m = m.decimate(1 - FACES / m.n_cells)
        p, f = np.asarray(m.points, "f8"), np.asarray(m.faces).reshape(-1, 4)[:, 1:]
        v = p[f]
        if np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() < 0:              # Volumen negativ: umdrehen
            f = f[:, ::-1]
        return p, f

    def panes(self, p, f):
        """Scheiben abtrennen. Wo gemessen wurde, entscheiden durchgehende Strahlen, sonst die Vorgabe.

        Rueckgabe: Punkte, Dreiecke (an den Scheibenraendern geteilt) und Kennung je Dreieck.
        """
        window = ndimage.gaussian_filter(self.window.astype("f4"), 1.)
        w = ndimage.map_coordinates(window, (((p - self.lo) / VOX - .5) / 2).T, order=1, mode="nearest")

        steep = np.clip((.975 - calm_normals(p, f, 4)[:, 2]) / .04, 0, 1)                       # durch ein Dach geht kein Strahl

        def vote(x):
            g, seen, trust = (self.look(a.reshape(self.n), x) for a in (self.glass, self.evidence, self.trust))
            return np.clip(3 * g, 0, 1) * steep * .75 + .25 * w, trust * np.clip((seen - 1) / 4, 0, 1)
        (own, a), (other, b) = vote(p), vote(p * [1, -1, 1])
        s = a * own + (1 - a) * (b * other + (1 - b) * w)
        s *= np.clip((p[:, 2] - belt(self.c) + .12) / .04, 0, 1)
        i = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]
        A = sparse.coo_matrix((np.ones(len(i)), i.T), (len(p),) * 2).tocsr()
        A = A + A.T + sparse.identity(len(p))
        A = sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A
        trust = np.maximum(a, b)
        for k in range(40):                               # Raender glaetten: gemessene auf etwa 8 cm, geratene auf 15 cm
            s = A @ s
            if k == 11:
                fine = s
        return cut(p, f, trust * fine + (1 - trust) * s - .45)
