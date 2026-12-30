"""Fotos der Autos: entzerrte Seitenansichten und Texturen (benutzt von 4e_cars.py).

Textur je Auto: fuenf gerade Ansichten (links, rechts, oben, vorn, hinten) und vier Raeder in einem Bild. Jeder Bildpunkt
gehoert zu einer Stelle der gemessenen Form und wird aus den Fotos geholt, die sie am schaerfsten zeigen. Was kein Foto
zeigt, kommt gespiegelt von der anderen Seite.
"""
from functools import lru_cache

import cv2

from car_shape import *
from views import Views

NEAR, FAR = 23.0, 38.0  # m; Fotos bis NEAR zaehlen, nur wenn es keine gibt, auch weiter entfernte bis FAR
TEXEL = 0.005           # m je Bildpunkt der Textur
MAX_VIEWS = 8
EXPOSURE = 0.010        # s, angenommene Belichtungszeit fuer die Bewegungsunschaerfe


class Photos:
    def __init__(self, z_ref):
        self.V, self.z = Views(), np.array([0, 0, z_ref])
        self.o = self.V.T[:, :3, 3] - self.z
        s = np.load(SLAM / "trajectory.npz")
        later = Trajectory(s["t"], s["T"])([x["t"] + .005 for x in self.V.items]) @ self.V.T_ins_cam
        self.later = inv(later)

    @lru_cache(maxsize=12)
    def labels(self, i):
        return cv2.imread(str(CLEAN / "labels" / (self.V.items[i]["file"][:-4] + ".png")), cv2.IMREAD_UNCHANGED)

    @lru_cache(maxsize=12)
    def image(self, i):
        return self.V.load(i, [0], raw=True)[0][:, :, ::-1] * self.V.vignette()[..., None]

    def project(self, i, w):
        """Punkte der Szene (USD-Hoehe) -> Pixel und Tiefe."""
        return self.V.project(i, w + self.z)

    def blur(self, i, w, u):
        """Weg der Bildpunkte waehrend der Belichtung in Pixeln."""
        q = apply(self.later[i], w + self.z)
        return np.linalg.norm(camera_pixels(q, self.V.f, self.V.c, self.V.k1) - u, axis=1) * EXPOSURE / .005

    def instance(self, i, u, weight=None):
        """Nummer des Fahrzeugs, das an den Pixeln u ueberwiegt, und sein Anteil."""
        j = u.round().astype(int).clip([0, 0], [1927, 1199])
        lab = self.labels(i)[j[:, 1], j[:, 0]]
        n = np.bincount(lab[:, 1][np.isin(lab[:, 0], [13, 14])], None if weight is None else weight[np.isin(lab[:, 0], [13, 14])], 256)
        return int(n.argmax()), float(n.max() / (len(u) if weight is None else max(weight.sum(), 1e-9)))

    def mask(self, i, inst, shrink=2):
        lab = self.labels(i)
        m = ((lab[..., 1] == inst) & np.isin(lab[..., 0], [13, 14])).astype("u1")
        return cv2.erode(m, np.ones((2 * shrink + 1,) * 2, "u1")) if shrink else m

    # ----------------------------------------------------------------------- Seitenansicht fuer die Radsuche
    def sides(self, c, side, x, z, n=3):
        """Ebene an der Seite des Autos aus bis zu n Fotos entzerrt: Liste aus Grauwerten (log), Maske, Kameraort."""
        R, t = frame(c)
        y = side * (c["width"] / 2 - .04)
        X, Z = np.meshgrid(x, z)
        W = np.c_[X.ravel(), np.full(X.size, y), Z.ravel()] @ R.T + t
        corner = np.array([[a, y, h] for a in (-c["length"] / 2, c["length"] / 2) for h in (0, .8)]) @ R.T + t
        away, out = np.hypot(*(self.o - t)[:, :2].T), []
        for zone in (away < 20, (away >= 20) & (away < FAR)):                                   # weit entfernte Fotos nur, wenn nahe fehlen
            cand = []
            for i in np.flatnonzero(zone):
                d = (self.o[i] - t) @ R - [0, y, .4]
                r = np.linalg.norm(d)
                cos = d[1] * side / r
                if cos < .2:
                    continue
                u, depth = self.project(i, corner)
                if depth.min() > 1:
                    cand.append((((u > 4) & (u < [1923, 1195])).all(1).mean() * cos / r, i))
            for s, i in sorted(cand, reverse=True)[:12]:
                u, depth = self.project(i, W)
                ok = ((depth > .5) & (u > 1).all(1) & (u < [1926, 1198]).all(1)).reshape(X.shape)
                core = ok & (abs(X) < c["length"] / 2) & (Z > .35)
                if core.sum() < 200:
                    continue
                inst, share = self.instance(i, u.reshape(*X.shape, 2)[core])
                share *= core.sum() / ((abs(X) < c["length"] / 2) & (Z > .35)).sum()
                if share < .35:
                    continue
                a = u.reshape(*X.shape, 2)
                g = cv2.remap(self.image(i).astype("f4").mean(-1), a[..., 0], a[..., 1], cv2.INTER_LINEAR)
                m = cv2.remap(self.mask(i, inst, 0), a[..., 0], a[..., 1], cv2.INTER_NEAREST)
                out.append((s * share, np.log(cv2.GaussianBlur(g, (0, 0), 1.2) + 12), (m > 0) & ok, (self.o[i] - t) @ R))
            if out:
                break
        out.sort(key=lambda v: -v[0])
        return y, [v[1:] for v in out[:n]]

    # ----------------------------------------------------------------------- Textur
    def rate(self, i, w, n, least, blocker):
        """Guete der Punkte w (Normalen n) in Foto i: Kehrwert der Flaeche, die ein Pixel dort abdeckt; 0 = nicht zu sehen.

        least: kleinster zulaessiger Kosinus zwischen Blick und Normale.
        """
        u, depth = self.project(i, w)
        d = w - self.o[i]
        r = np.linalg.norm(d, axis=1)
        d = d / r[:, None]
        cos = -(d * n).sum(1)
        ok = (cos > least) & (depth > .3) & (u > 4).all(1) & (u < [1923, 1195]).all(1)
        k = np.flatnonzero(ok)
        if len(k):
            ok[k] = cast(blocker, np.tile(self.o[i], (len(k), 1)), d[k]) > r[k] - .035 / np.maximum(cos[k], .25)
        px = r / self.V.f[0] * np.sqrt(1 + self.blur(i, w, u) ** 2)
        return u, np.where(ok, np.maximum(cos, 0) ** .8 * .008 / px, 0)

    def charts(self, p, f, pane, wheels):
        """Gerade Ansichten der Form. Je Ansicht: Punkte, Normalen, Gueltigkeit und Lage im Texturbild."""
        lo, hi = p.min(0) - .02, p.max(0) + .02
        Y = max(-lo[1], hi[1])
        n = [int(np.ceil(v / TEXEL)) for v in (hi[0] - lo[0], 2 * Y, hi[2] + .02)]
        ax = [lo[0] + TEXEL * (np.arange(n[0]) + .5), -Y + TEXEL * (np.arange(n[1]) + .5), -.02 + TEXEL * (np.arange(n[2]) + .5)]
        sc, N = scene(p, f), calm_normals(p, f)
        out = []
        row = 0
        for name, a, b, axis, sign in (("left", 0, 2, 1, 1), ("right", 0, 2, 1, -1), ("top", 0, 1, 2, 1), ("front", 1, 2, 0, 1), ("rear", 1, 2, 0, -1)):
            B, A = np.meshgrid(ax[b], ax[a], indexing="ij")
            q = np.zeros((A.size, 3))
            q[:, a], q[:, b], q[:, axis] = A.ravel(), B.ravel(), sign * 9
            d = np.zeros((A.size, 3))
            d[:, axis] = -sign
            h = sc.run(q.astype("f4"), d.astype("f4"), query="INTERSECT", output=True)
            ok = h["primID"] >= 0
            q[ok, axis] -= sign * h["tfar"][ok]
            tri = f[np.where(ok, h["primID"], 0)]
            u, v = h["u"][:, None], h["v"][:, None]
            nn = unit(N[tri[:, 0]] * (1 - u - v) + N[tri[:, 1]] * u + N[tri[:, 2]] * v)
            col = n[1] if name == "rear" else 0
            out.append(dict(name=name, shape=A.shape, p=q, n=nn, ok=ok, pane=ok & pane[np.where(ok, h["primID"], 0)], axes=(a, b, axis, sign), row=row, col=col, start=(ax[a][0], ax[b][0])))
            row += 0 if name == "front" else A.shape[0]
        for j, w in enumerate(wheels):
            m = int(np.ceil(2 * w["r"] / TEXEL))
            e = (np.arange(m) + .5) * TEXEL - w["r"]
            B, A = np.meshgrid(e, e, indexing="ij")
            q = np.c_[A.ravel() + w["x"], np.full(A.size, w["side"] * w["face"]), B.ravel() + w["z"]]
            out.append(dict(name=f"wheel{j}", shape=A.shape, p=q, n=np.tile([0., w["side"], 0.], (len(q), 1)), ok=np.hypot(A, B).ravel() < w["r"], pane=np.zeros(len(q), bool),
                            row=row, col=j * 170, axes=(0, 2, 1, w["side"]), start=(w["x"] - w["r"] + TEXEL / 2, w["z"] - w["r"] + TEXEL / 2)))
        return out, (row + 170, max(n[0], 2 * n[1], 680))

    def texture(self, c, p, f, pane, wheels, blocker):
        """Texturbild (BGR), Pixelkoordinaten je Dreiecksecke, Art je Dreieck (0 keine, 1 Foto, 2 gespiegelt, 3 aufgefuellt) und Radscheiben."""
        R, t = frame(c)
        charts, size = self.charts(p, f, pane, wheels)
        P = np.concatenate([a["p"] for a in charts])
        n = np.concatenate([a["n"] for a in charts])
        ok = np.concatenate([a["ok"] for a in charts])
        # Lack, der nach oben zeigt, spiegelt bei flachem Blick nur noch den Himmel
        least = np.concatenate([np.where((a["n"][:, 2] > .6) & ~a["pane"], .28, .2) for a in charts])
        W, N = P @ R.T + t, n @ R.T
        few = np.flatnonzero(ok)[::97]                    # Stichprobe fuer die Auswahl der Fotos
        away = np.linalg.norm(self.o - t, axis=1)
        for zone in (away < NEAR, (away >= NEAR) & (away < FAR)):
            cand = []
            for i in np.flatnonzero(zone):
                u, s = self.rate(i, W[few], N[few], least[few], blocker)
                if (s > 0).mean() < .02:
                    continue
                inst, share = self.instance(i, u[s > 0], s[s > 0])
                if share < .5:
                    continue
                j = u.round().astype(int).clip([0, 0], [1927, 1199])
                lab = self.labels(i)[j[:, 1], j[:, 0]]
                cand.append((i, inst, s * ((lab[:, 1] == inst) & np.isin(lab[:, 0], [13, 14]))))
            if cand:
                break
        best, chosen = np.zeros(len(few)), []
        while cand and len(chosen) < MAX_VIEWS:
            gain = [np.maximum(s - 1.15 * best, 0).sum() for *_, s in cand]
            k = int(np.argmax(gain))
            if gain[k] < max(.01 * best.sum(), .3):
                break
            chosen.append(cand[k][:2])
            best = np.maximum(best, cand.pop(k)[2])
        image, kind = np.zeros((*size, 3), "f4"), np.zeros(size, "u1")
        if not chosen:
            return None
        # Farben und Gewichte aller gewaehlten Fotos an allen Bildpunkten
        col, wt = np.zeros((len(chosen), len(P), 3), "f4"), np.zeros((len(chosen), len(P)), "f4")
        on = np.flatnonzero(ok)
        for a, (i, inst) in enumerate(chosen):
            u, s = self.rate(i, W[on], N[on], least[on], blocker)
            m = self.mask(i, inst, 3)
            soft = np.minimum(cv2.distanceTransform(m, cv2.DIST_L2, 3) / 10, 1)               # zum Rand des Autos hin ausblenden
            k = s > 0
            col[a, on[k]], _ = Views.sample(self.image(i).astype("f4"), m, u[k])
            wt[a, on[k]] = s[k] * Views.sample(np.repeat(soft[..., None], 3, 2).astype("f4"), m, u[k])[0][:, 0]
        # Helligkeit und Farbe der Fotos aneinander angleichen
        V = len(chosen)
        A, b = [np.eye(V) * .3], [np.zeros((V, 3))]
        thin = on[::23]
        for i in range(V):
            for j in range(i):
                k = thin[(wt[i, thin] > 0) & (wt[j, thin] > 0)]
                if len(k) > 60:
                    e = np.zeros(V)
                    e[i], e[j] = 1, -1
                    A.append(e[None] * 2)
                    b.append(2 * np.median(np.log(col[j, k] + 8) - np.log(col[i, k] + 8), 0)[None])
        gain = np.exp(np.linalg.lstsq(np.concatenate(A), np.concatenate(b), rcond=None)[0]).clip(.6, 1.7)
        col *= gain[:, None].astype("f4")
        pos = 0
        tiles = []
        for a in charts:
            m = a["ok"].size
            tiles.append(mix(col[:, pos:pos + m].reshape(V, *a["shape"], 3), wt[:, pos:pos + m].reshape(V, *a["shape"])))
            pos += m
        # Lackfarbe: Tueren zwischen Schweller und Guertellinie
        door = [im[(k > 0) & (~a["pane"] & (a["p"][:, 2] > .5 * belt(c)) & (a["p"][:, 2] < belt(c) - .06) & (abs(a["p"][:, 0]) < .33 * c["length"])).reshape(k.shape)]
                for a, (im, k, _) in zip(charts[:2], tiles)]
        door = np.concatenate(door)
        paint = np.median(door, 0) if len(door) > 500 else np.array(c["rgb"], float)[::-1]
        tiles = complete(tiles, charts, paint)
        for a, (im, k) in zip(charts, tiles):
            h, w = a["shape"]
            image[a["row"]:a["row"] + h, a["col"]:a["col"] + w] = im
            kind[a["row"]:a["row"] + h, a["col"]:a["col"] + w] = k
        image[kind == 0] = paint
        # Dreiecke den Ansichten zuordnen
        fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        fn = unit(fn) + vertex_normals(p, f)[f].mean(1)
        uv, face_kind, order = np.zeros((len(f), 3, 2)), np.zeros(len(f), "u1"), np.argsort(-np.stack([fn[:, a["axes"][2]] * a["axes"][3] for a in charts[:5]], 1), axis=1)
        mid = p[f].mean(1)
        open_ = np.ones(len(f), bool)
        for rank in range(3):
            for j, a in enumerate(charts[:5]):
                e, g, axis, sign = a["axes"]
                k = np.flatnonzero(open_ & (order[:, rank] == j) & (fn[:, axis] * sign > .25))
                if not len(k):
                    continue
                grid = lambda q: np.stack([(q[..., e] - a["start"][0]) / TEXEL, (q[..., g] - a["start"][1]) / TEXEL], -1)
                h, w = a["shape"]
                m = grid(mid[k]).round().astype(int).clip(0, [w - 1, h - 1])
                front = abs(a["p"][:, axis].reshape(h, w)[m[:, 1], m[:, 0]] - mid[k][:, axis]) < .03               # nicht hinter etwas anderem
                xy = grid(p[f[k]])
                ij = xy.round().astype(int).clip(0, [w - 1, h - 1])
                kk = kind[a["row"]:a["row"] + h, a["col"]:a["col"] + w]
                at = np.c_[kk[ij[..., 1], ij[..., 0]], kk[m[:, 1], m[:, 0]]]
                good = front & (at > 0).all(1)
                uv[k[good]] = xy[good] + [a["col"], a["row"]]
                face_kind[k[good]] = at[good, -1]
                open_[k[good]] = False
        discs = [dict(kind=int(np.median(k[k > 0])) if (k > 0).mean() > .5 else 0, col=a["col"], row=a["row"], size=a["shape"][0])
                 for a, (_, k) in zip(charts[5:], tiles[5:])]
        return image, uv, face_kind, discs, paint, [int(i) for i, _ in chosen]


def mix(col, wt):
    """Fotos einer Ansicht zusammensetzen. Rueckgabe: Bild, Maske, Guete.

    Wenige grosse Stuecke statt vieler kleiner: Das wichtigste Foto bekommt alles, was es annaehernd so scharf zeigt wie
    das beste. An den Grenzen gehen nur die groben Farben weich ineinander ueber, damit nichts doppelt erscheint.
    """
    blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
    have = wt > 0
    even = np.stack([blur(w, 6) / np.maximum(blur(h.astype("f4"), 6), 1e-3) for w, h in zip(wt, have)]) * have
    top = even.max(0)
    label = np.full(top.shape, 255, "u1")
    for a in np.argsort(-wt.sum((1, 2))):
        label[(label == 255) & have[a] & (even[a] > .6 * top)] = a
    calm = cv2.medianBlur(label, 21)                      # kleine Inseln weg
    ok = np.take_along_axis(have, np.minimum(calm, len(wt) - 1)[None].astype(int), 0)[0] & (calm < 255) & (label < 255)
    label = np.where(ok, calm, label)
    low, total, fine = np.zeros(col.shape[1:], "f4"), np.full(top.shape, 1e-9, "f4"), np.zeros(col.shape[1:], "f4")
    for a in range(len(col)):
        m = have[a].astype("f4")
        k = label == a
        if not k.any():
            continue
        base = blur(col[a] * m[..., None], 10) / np.maximum(blur(m, 10), 1e-3)[..., None]
        w = blur(k.astype("f4"), 12) * m
        low += base * w[..., None]
        total += w
        fine[k] = (col[a] - base)[k]
    return np.clip(low / total[..., None] + fine, 0, 255), (label < 255).astype("u1"), top


def extend(im, have, goal):
    """Farben der bekannten Bildpunkte in die Umgebung fortsetzen und auf 30 cm in die Zielfarbe auslaufen lassen."""
    out, rest = np.zeros(im.shape, "f4"), np.ones(have.shape, "f4")
    m = have.astype("f4")
    for s in (2, 6, 15, 40):
        b = cv2.GaussianBlur(m, (0, 0), s)
        a = rest * np.minimum(b / .15, 1)
        out += (cv2.GaussianBlur(im * m[..., None], (0, 0), s) / np.maximum(b, 1e-4)[..., None]) * a[..., None]
        rest -= a
    out += goal * rest[..., None]
    t = np.clip(cv2.distanceTransform(1 - have.astype("u1"), cv2.DIST_L2, 5) * TEXEL / .30, 0, 1)[..., None]
    t = t * t * (3 - 2 * t)
    return np.where(have[..., None], im, out * (1 - t) + goal * t)


def complete(tiles, charts, paint):
    """Luecken fuellen: zuerst gespiegelt, dann in die Lackfarbe auslaufend. Scheiben und Lack bleiben dabei getrennt."""
    def join(im, k, other, ko):
        """im behalten, wo ein Foto da ist; sonst other; am Rand 5 cm weich."""
        ko = ko > 0
        if not ko.any():
            return im, k
        a = np.minimum(cv2.distanceTransform((k > 0).astype("u1"), cv2.DIST_L2, 3) / 10, 1).astype("f4") if (k > 0).any() else np.zeros(k.shape, "f4")
        a = np.where(ko, a, (k > 0).astype("f4"))[..., None]
        return im * a + np.where(ko[..., None], other, 0) * (1 - a), np.where(k > 0, k, np.where(ko, 2, 0)).astype("u1")

    out = []
    flip = {"left": (1, None), "right": (0, None), "top": (2, 0), "front": (3, 1), "rear": (4, 1)}
    good = [q[a["ok"].reshape(a["shape"])].mean() * (k > 0).sum() / a["ok"].sum() for a, (_, k, q) in zip(charts[5:], tiles[5:])]
    for j, a in enumerate(charts):
        im, k, q = tiles[j]
        ok = a["ok"].reshape(a["shape"])
        if a["name"] in flip:
            o, axis = flip[a["name"]]
            m, km, qm = tiles[o] if axis is None else [np.flip(v, axis) for v in tiles[o]]
            weak = (km > 0) & (cv2.GaussianBlur(q, (0, 0), 8) < .4 * cv2.GaussianBlur(np.ascontiguousarray(qm), (0, 0), 8))
            im, k = join(im, np.where(weak, 0, k).astype("u1"), m, km)                          # das Foto der anderen Seite ist viel schaerfer
            pane, whole = a["pane"].reshape(a["shape"]), im.astype("f4")
            for part, goal in ((~pane, paint), (pane, np.array([38., 32, 28]))):
                im = np.where(part[..., None], extend(whole, (k > 0) & part, np.asarray(goal, "f4")), im)
            k = np.where((k == 0) & ok, 3, k).astype("u1")
        else:                                             # Raeder gleichen sich: ein schlecht sichtbares uebernimmt das beste Foto
            b = int(np.argmax(good))
            if good[b] < .06:                             # nur flach oder von weitem gesehen: lieber eine einfache Felge
                k = np.zeros_like(k)
            elif good[j - 5] < .6 * good[b]:
                im, k, _ = tiles[b + 5]
                k = np.where(k > 0, 2, 0).astype("u1")
            if (k > 0).any():
                im = extend(im.astype("f4"), k > 0, np.full(3, 30., "f4"))
                near = cv2.distanceTransform((k == 0).astype("u1"), cv2.DIST_L2, 5) * TEXEL < .08
                k = np.where((k == 0) & near & ok, 2, k).astype("u1")
        out.append((im, k))
    return out
