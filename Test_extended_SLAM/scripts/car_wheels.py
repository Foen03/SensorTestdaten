"""Raeder eines Autos: Achslage, Hoehe, Radius und Aussenflaeche (benutzt von 4e_cars.py).

Drei Hinweise werden zusammengezaehlt:
- LiDAR-Tiefenbild der Seite: Reifen und Kotfluegel liegen aussen, der Spalt im Radlauf dazwischen tiefer.
- LiDAR am Boden: Strahlen knapp ueber der Strasse enden am Reifen und gehen neben ihm unter dem Auto durch.
- Fotos: Die Felge ist ein geschlossener heller oder dunkler Kreis.
"""
from car_shape import *

D = 0.02                                # m, Raster des Tiefenbilds
TYRE = np.arange(.29, .391, .01)        # Reifenradien
RIM = np.arange(.17, .281, .01)         # Felgenradien
HUB = np.arange(.26, .391, .01)         # Hoehe der Radmitte
STEP = 0.01                             # m, Raster der Achslage


def side_depth(c, q, o, side):
    """Seitenansicht aus LiDAR-Punkten: Tiefe hinter der Seitenebene je Zelle und Belegung."""
    L, W = c["length"], c["width"]
    d = unit(q - o)
    r = np.linalg.norm(q - o, axis=1)
    y = q[:, 1] * side - W / 2
    k = (-d[:, 1] * side > .2) & (r < 30) & (y > -.45) & (y < .12) & (q[:, 2] > .03) & (q[:, 2] < 1.0) & (abs(q[:, 0]) < L / 2 + PAD_X)
    nx, nz = int((L + 2 * PAD_X) / D), 50
    j = ((q[k, 0] + L / 2 + PAD_X) / D).astype(int).clip(0, nx - 1) * nz + (q[k, 2] / D).astype(int).clip(0, nz - 1)
    w, y, n = 1 / (1 + (r[k] / 10) ** 2), y[k], nx * nz
    z = np.bincount(j, w * y, n) / np.maximum(np.bincount(j, w, n), 1e-9)
    for _ in range(4):                                    # Ausreisser heruntergewichten
        g = w / (1 + ((y - z[j]) / .04) ** 2)
        z = np.bincount(j, g * y, n) / np.maximum(np.bincount(j, g, n), 1e-9)
    cnt = np.minimum(np.bincount(j, minlength=n), 20).reshape(nx, nz).astype(float)
    B = ndimage.gaussian_filter(cnt, .7)
    return ndimage.gaussian_filter(cnt * z.reshape(nx, nz), .7) / np.maximum(B, 1e-9), np.minimum(B, 4)


def arch_score(z, w):
    """Je Achslage und Reifenradius: Wie deutlich liegt der Ring um den Reifen tiefer als Reifen und Kotfluegel? 0 bis 1."""
    nx, nz = z.shape
    h, Z = np.arange(-30, 31) * D, (np.arange(nz) + .5) * D
    P, Q = (np.pad(a, ((30, 30), (0, 0))) for a in (w, w * z))
    P, Q = (np.lib.stride_tricks.sliding_window_view(a, 61, axis=0).transpose(0, 2, 1).reshape(nx, -1) for a in (P, Q))
    out = np.zeros((nx, len(TYRE)))
    for a, r in enumerate(TYRE):
        rho, up = np.hypot(h[:, None], Z[None] - r), Z[None] > r - .10

        def ring(lo, hi):
            K = ((rho > lo) & (rho < hi) & up).ravel().astype(float)
            s = P @ K
            return Q @ K / np.maximum(s, 1e-9), s / (4 * K.sum())
        (tyre, c0), (gap, c1), (body, c2) = ring(r - .07, r - .005), ring(r + .015, r + .06), ring(r + .09, r + .16)
        s = np.minimum(np.clip(body - gap, -.10, .10), np.clip(tyre - gap, -.10, .10) + .02) * 10
        out[:, a] = np.where(np.minimum(c0, c2) > .15, s * np.sqrt(np.minimum(1, c1 / .25)), 0)
    return ndimage.gaussian_filter1d(out, 1., axis=0)


def contact_score(c, q, o, side, x):
    """Je Achslage: Enden Strahlen 4 bis 14 cm ueber dem Boden in der Seitenebene, daneben aber nicht? Hoechstens 1."""
    d = q - o
    r = np.linalg.norm(d, axis=1)
    s = (side * (c["width"] / 2 - .03) - o[:, 1]) / np.where(abs(d[:, 1]) < 1e-9, 1e-9, d[:, 1])
    k = (-d[:, 1] * side > .2 * r) & (s > 0) & (r < 30)
    P, behind = (o + d * s[:, None])[k], ((1 - s) * abs(d[:, 1]))[k]
    low = (P[:, 2] > .04) & (P[:, 2] < .14)
    e = np.r_[x - STEP / 2, x[-1] + STEP / 2]
    stop, go = (np.convolve(np.histogram(P[low & a, 0], e)[0].astype(float), np.ones(3), "same") for a in (abs(behind) < .07, behind > .25))
    v = (stop - go) / (stop + go + 3)
    n = 46                                                # Sehne eines Reifens in 9 cm Hoehe
    K = np.r_[-np.ones(12) / 24, np.zeros(3), np.ones(n) / n, np.zeros(3), -np.ones(12) / 24]
    return ndimage.maximum_filter1d(np.convolve(v, K[::-1], "same"), 13).clip(-.5, 1.5) / 1.5


def rim_score(g, m, x, z):
    """Kreiskante der Felge: mittlerer Helligkeitssprung laengs des Kreises, geteilt durch seine Streuung.

    Rueckgabe je Achslage, Nabenhoehe und Felgenradius; positiv, wenn die Felge heller ist als der Reifen.
    """
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    out = np.zeros((len(x), len(HUB), len(RIM)), "f4")
    m = ndimage.binary_erosion(m, np.ones((3, 3)))
    base = np.arange(len(x))[:, None]
    for h, zc in enumerate(HUB):
        for k, r in enumerate(RIM):
            if r > zc - .05:
                continue
            v = []
            for rr in (r - .025, r + .025):
                i = base + np.round(rr * np.cos(a) / STEP).astype(int)
                j = np.round((zc + rr * np.sin(a) - z[0]) / STEP).astype(int).clip(0, len(z) - 1)
                ok = (i >= 0) & (i < len(x))
                i = i.clip(0, len(x) - 1)
                v.append((g[j, i], m[j, i] & ok))
            ok = v[0][1] & v[1][1]
            d = np.where(ok, v[0][0] - v[1][0], 0)
            n = ok.sum(1)
            mu = d.sum(1) / np.maximum(n, 1)
            sd = np.sqrt((np.where(ok, d - mu[:, None], 0) ** 2).sum(1) / np.maximum(n, 1))
            out[:, h, k] = np.where(n > 28, mu / (sd + .15), 0)
    return out


def polar(g, m, x, z, xc, zc):
    """Raeder um die Mitten (xc, zc) als Polarbilder (Radius x Winkel), ohne Mittelwert; dazu der Anteil sichtbarer Bildpunkte."""
    a, rho = np.linspace(0, 2 * np.pi, 72, endpoint=False), np.arange(.03, .36, .01)
    i = (xc.ravel()[:, None, None] + rho[:, None] * np.cos(a) - x[0]) / STEP
    j = (zc.ravel()[:, None, None] + rho[:, None] * np.sin(a) - z[0]) / STEP
    ok = ndimage.map_coordinates(m.astype("f4"), [j, i], order=1) > .99
    v = np.where(ok, ndimage.map_coordinates(g, [j, i], order=1), 0)
    mean = v.sum((1, 2), keepdims=True) / np.maximum(ok.sum((1, 2), keepdims=True), 1)
    return np.where(ok, v - mean, 0) * np.sqrt(rho)[:, None], ok.mean((1, 2))


def rims(views, x, z, plane, front, rear):
    """Felgen einer Seite aus mehreren Fotos. Rueckgabe je Achslage: Guete (0 bis etwa 1,5) und Nabenhoehe.

    Zuerst zaehlt die Kreiskante. Vorder- und Hinterrad haben die gleiche Felge: Hoehe, Radius und Farbe muessen passen.
    Danach wird das schlechter erkannte Rad als gedrehte Kopie des besseren gesucht, das ist auf 1 bis 3 cm genau.
    """
    single, weight = [], []
    for g, m, cam in views:                               # je Foto 5 cm Spielraum, denn die Tiefe der Felge ist nicht genau bekannt
        v = rim_score(g, m, x, z)
        single.append(np.stack([np.maximum(v, 0), np.maximum(-v, 0)]))
        weight.append(1 / (1 + (abs((x - cam[0]) / (plane - cam[1])) / 3) ** 2))                  # sehr schraege Fotos zaehlen weniger
    total = sum(ndimage.maximum_filter1d(v, 11, axis=1) * w[:, None, None] for v, w in zip(single, weight)) / len(views)
    total = ndimage.gaussian_filter1d(total, 2, axis=1)
    f, r = (np.minimum(total[:, k].max(1), 1.5) for k in (front, rear))
    like = lambda a: ndimage.maximum_filter(a, (1, 7, 5))                                       # hoechstens 3 cm in der Hoehe und 2 cm im Radius verschieden
    pair = np.maximum(f + like(r), r + like(f))
    c, h, r = np.unravel_index(pair.argmax(), pair.shape)
    pick = (c, slice(None), slice(max(h - 3, 0), h + 4), slice(max(r - 2, 0), r + 3))
    near = total[pick]
    score, hub = near.max((1, 2)), HUB[pick[2]][near.max(2).argmax(1)]
    best = int(np.where(front | rear, score, 0).argmax())
    if score[best] < .5:
        return score, hub
    other = np.flatnonzero(rear if front[best] else front)
    dz = np.arange(-.04, .041, .01)
    copy, height, seen = np.zeros((3, len(x)))
    for (g, m, cam), v, w in zip(views, single, weight):
        own = v[pick][max(best - 6, 0):best + 7]          # Lage des Bezugsrads in diesem Foto
        i, j, _ = np.unravel_index(own.argmax(), own.shape)
        i, hz = i + max(best - 6, 0), HUB[pick[2]][j]
        ref, ok = polar(g, m, x, z, x[[i]], np.array([hz]))
        if ok[0] < .8:
            continue
        X, Z = np.meshgrid(x[other], hz + dz, indexing="ij")
        P, ok = polar(g, m, x, z, X, Z)
        turn = np.fft.irfft(np.fft.rfft(P, axis=2) * np.conj(np.fft.rfft(ref, axis=2)), P.shape[2], axis=2).sum(1).max(1)
        q = np.where(ok > .75, turn / np.sqrt((P ** 2).sum((1, 2)) * (ref ** 2).sum() + 1e-9), 0).reshape(X.shape)
        at = other - i + best                             # Abstand der Raeder zaehlt, nicht die Lage im einzelnen Foto
        k = (at >= 0) & (at < len(x))
        np.add.at(copy, at[k], w[i] * q.max(1)[k])
        np.add.at(height, at[k], w[i] * (hz + dz[q.argmax(1)])[k])
        np.add.at(seen, at[k], w[i] * (ok.reshape(X.shape).max(1) > .75)[k])
    match = ndimage.gaussian_filter1d(np.where(seen > 0, copy / np.maximum(seen, 1e-9), 0), 1.5) * (seen > .3)
    if match.max() > .65:                                 # Aehnlichkeit 0,65 und mehr ist ein Rad
        zone = np.zeros(len(x), bool)
        zone[other] = True
        score = np.where(zone, np.clip((match - .5) / .3, 0, 1.2), score)
        hub = np.where(zone & (seen > 0), height / np.maximum(seen, 1e-9) * (seen > 0), hub)
    return score, hub


def wheelbase(length):
    """Ueblicher Radstand."""
    return float(np.clip(.60 * length, 2.35, 2.95))


def find(c, q, o, bq, bo, photos):
    """Die vier Raeder eines Autos. q, o: Treffer und Sensororte; bq, bo: vorbeigehende Strahlen."""
    L, W = c["length"], c["width"]
    x = np.arange(-L / 2 - PAD_X, L / 2 + PAD_X, STEP)
    z = np.arange(-.02, .80, STEP)
    aq, ao = np.r_[q, bq], np.r_[o, bo]
    total, sides = np.zeros((len(x), len(TYRE))), {}
    for side in (1, -1):
        depth, w = side_depth(c, q, o, side)
        s = dict(arch=np.zeros_like(total), photo=np.zeros(len(x)), low=np.zeros(len(x)))
        if (w > 0).mean() > .06:
            grid = -L / 2 - PAD_X + D * (np.arange(len(depth)) + .5)
            a = arch_score(depth, w)
            s["arch"] = np.stack([np.interp(x, grid, a[:, k]) for k in range(len(TYRE))], 1)
            s["low"] = contact_score(c, aq, ao, side, x)
        y, views = photos.sides(c, side, x, z)
        if views:
            s["photo"], s["hub"] = rims(views, x, z, y, (x > .7) & (x < L / 2 + .3), (x < -.6) & (x > -L / 2 + .3))
            s["from"] = views[0][2]
        s["plane"] = y
        if (w > 0).mean() > .06 or views:
            sides[side] = s
            total += np.minimum(s["photo"], 1)[:, None] + s["arch"] + .35 * s["low"][:, None]
    default = .325 if c["height"] < 1.63 else .35
    pick = None
    if sides:
        total -= .08 * ((TYRE - default) / .04) ** 2
        # Ueberhang: vorn selten mehr als 1,05 m, hinten selten mehr als 1,25 m; Radstand meist 2,45 bis 3,0 m
        f, r = np.flatnonzero((x > .7) & (x < L / 2 + .3)), np.flatnonzero((x < -.6) & (x > -L / 2 + .3))
        pf, pr = np.clip(L / 2 - 1.05 - x[f], 0, None) / .15, np.clip(x[r] + L / 2 - 1.25, 0, None) / .15
        base = x[f][:, None] - x[r][None]
        prior = -.3 * ((np.clip(2.45 - base, 0, None) + np.clip(base - 3.0, 0, None)) / .25) ** 2 - .3 * pf[:, None] ** 2 - .3 * pr[None] ** 2
        M = total[f][:, None] + total[r][None] + prior[..., None]
        i, j, k = np.unravel_index(M.argmax(), M.shape)
        pick = {0: (f[i], total[f[i], k]), 1: (r[j], total[r[j], k])}
        radius = float(TYRE[k]) if max(s["arch"][[f[i], r[j]], k].max() for s in sides.values()) > .25 else default
    if pick is None or max(v[1] for v in pick.values()) < .45:
        radius, pick = default, {}
    found = {}
    for axle, (i, score) in pick.items():
        for side, s in sides.items():
            near = slice(max(i - 9, 0), i + 10)
            ring = s["arch"][:, np.argmin(abs(TYRE - radius))]
            p, a = near.start + int(s["photo"][near].argmax()), near.start + int(ring[near].argmax())
            if s["photo"][p] > .35:
                t = (x[p] - s["from"][0]) / (s["plane"] - s["from"][1])
                e = dict(x=float(x[p]), z=float(s["hub"][p]), source="photo", score=float(s["photo"][p]), at=s["from"], sd=np.hypot(.015, .03 * t))
            elif ring[a] > .25:
                e = dict(x=float(x[a]), source="lidar", score=float(ring[a]), sd=.04)
            elif score > .45 and s["low"][i] > .35:
                e = dict(x=float(x[i]), source="contact", score=float(s["low"][i]), sd=.06)
            else:
                continue
            found[axle, side] = e
    # Achse: beide Seiten gemeinsam, die genauere zaehlt mehr; eine fehlende Achse ueber den ueblichen Radstand
    axis = {}
    for axle in (0, 1):
        e = [found[axle, s] for s in (1, -1) if (axle, s) in found]
        if e:
            axis[axle] = float(np.average([v["x"] for v in e], weights=[v.pop("sd") ** -2 for v in e]))
    usual = wheelbase(L)
    if not axis:
        axis = {0: .005 * L + usual / 2, 1: .005 * L - usual / 2}
    if 0 not in axis:
        axis[0] = axis[1] + usual
    if 1 not in axis:
        axis[1] = axis[0] - usual
    out = []
    for axle in (0, 1):
        for side in (1, -1):
            e, other = found.get((axle, side)), found.get((axle, -side))
            w = dict(x=axis[axle], z=radius - .01, source="mirrored" if other else "assumed", score=0.)
            if e:
                w.update(e)
                w["x"] = float(np.clip(w["x"], axis[axle] - .05, axis[axle] + .05))
            y = q[:, 1] * side
            disc = (y > W / 2 - .16) & (y < W / 2 + .05) & (np.hypot(q[:, 0] - w["x"], q[:, 2] - radius) < .85 * radius)
            disc &= -unit(q - o)[:, 1] * side > .2
            w["face"] = float(np.clip(np.percentile(y[disc], 75) if disc.sum() > 60 else W / 2 - .03, W / 2 - .10, W / 2 + .01))
            if "at" in w:                                 # Foto wurde in einer etwas anderen Ebene ausgewertet
                a = w.pop("at")
                w["x"] += float((w["x"] - a[0]) * (side * w["face"] - sides[side]["plane"]) / (sides[side]["plane"] - a[1]))
            out.append(dict(w, z=float(np.clip(w["z"], radius - .04, radius)), r=radius, side=side, axle=axle))
    return out


def visible_front(c, q, o):
    """Geschaetzte Lage der Front, wenn nur die Seite des Autos zu sehen war; 0, wenn die Front selbst gemessen ist.

    Vor der Front biegt die Seite in einem Bogen nach innen. Von der Seite gesehen endet sie etwa 20 cm vor der Front,
    schraeg von hinten gesehen bis zu 65 cm. Die Zahlen sind an fuenf Autos mit bekannter Laenge eingestellt.
    """
    L, W = c["length"], c["width"]
    k = (q[:, 2] > .3) & (q[:, 2] < .9)
    if (k & (abs(q[:, 1]) < .3 * W) & (abs(q[:, 0] - L / 2) < .25)).sum() >= 30:
        return 0.
    k &= abs(q[:, 1]) > .35 * W
    x, d = q[k, 0], (q - o)[k, :2]
    n = np.histogram(x, np.arange(0, L / 2 + PAD_X, .1))[0]
    usual = np.median(n[8:16])
    if usual <= 5:
        return 0.
    end = .1 * (np.flatnonzero(n > .25 * usual).max() + 1)
    d = d[(x > end - .3) & (x < end)]
    ahead = float(np.clip(np.percentile(d[:, 0] / np.hypot(*d.T), 25), 0, 1))                   # 0: von der Seite, 1: von hinten
    return end + .20 + .65 * (1 - np.sqrt(1 - ahead ** 2))


def fix_length(c, ws, q, o, front=(.70, .86), rear=(.55, .78)):
    """Laenge ergaenzen, wo ein Ende des Autos nicht zu sehen war.

    Ragt eine gemessene Achse fast aus dem Rechteck, gilt der uebliche Ueberhang. front, rear: kleinster glaubhafter und
    ueblicher Abstand von der Achse zur Stossstange. Rueckgabe: Auto, Raeder, Verschiebung.
    """
    L, ws = c["length"], [dict(w) for w in ws]
    end = [max(L / 2, visible_front(c, q, o)), L / 2]
    seen = [next((w["x"] for w in ws if w["axle"] == k and w["source"] in ("photo", "lidar", "contact")), None) for k in (0, 1)]
    for k, sign, (least, usual) in ((0, 1, front), (1, -1, rear)):
        if seen[k] is not None and end[k] - sign * seen[k] < least:
            end[k] = sign * seen[k] + usual
    s, new = (end[0] - end[1]) / 2, float(sum(end))
    if new == L:
        return c, ws, 0.
    for w in ws:                                          # angenommene Achse: Radstand passend zur neuen Laenge
        other = seen[1 - w["axle"]]
        if seen[w["axle"]] is None and other is not None:
            w["x"] = other + (1 if w["axle"] == 0 else -1) * wheelbase(new)
    return dict(moved(c, dx=s), length=new, length_from="estimated"), [dict(w, x=float(w["x"] - s)) for w in ws], s
