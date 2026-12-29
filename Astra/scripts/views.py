"""Zugriff auf die segmentierten Kamerabilder mit SLAM-Posen (zum Texturieren)."""
import cv2

from common import *


class Views:
    def __init__(self):
        s = np.load(SLAM / "trajectory.npz")
        T_cam_lidar, self.f, self.c, self.k1 = load_camera()
        self.T_ins_cam = s["T_ins_lidar"] @ inv(T_cam_lidar)
        self.K = np.array([[self.f[0], 0, self.c[0]], [0, self.f[1], self.c[1]], [0, 0, 1]])
        self.items = [x for x in load_json(EXTRACT / "images.json")
                      if (CLEAN / "labels" / (x["file"][:-4] + ".png")).exists()]
        self.T = Trajectory(s["t"], s["T"])([x["t"] for x in self.items]) @ self.T_ins_cam     # map<-cam
        self.Ti = inv(self.T)

    def __len__(self):
        return len(self.items)

    def vignette(self):
        """Radialer Helligkeitsabfall, geschaetzt aus Fahrbahnpixeln vieler Bilder (Median je Radius)."""
        f = GEOM / "vignette.npy"
        if not f.exists():
            yy, xx = np.mgrid[0:1200:8, 0:1928:8]
            r = np.hypot(xx - self.K[0, 2], yy - self.K[1, 2])
            b = np.minimum((r / 60).astype(int), 18)
            rows = []
            for k in range(0, len(self), 4):
                im, m, _ = self.load(k, [0], raw=True)
                g, ok = im[::8, ::8].mean(-1), m[::8, ::8] > 0
                rows.append([np.median(g[ok & (b == q)]) if (ok & (b == q)).sum() > 40 else np.nan for q in range(19)])
            # paarweise Verhaeltnisse benachbarter Ringe, damit verschieden helle Bilder nicht stoeren
            l = np.log(np.array(rows))
            step = np.nan_to_num(np.nanmedian(np.diff(l, axis=1), axis=0))
            c = np.r_[0, np.cumsum(step)]
            rc = (np.arange(19) + .5) * 60
            A = np.stack([rc ** 2, rc ** 4], 1) / [1e6, 1e12]
            use = rc > 350
            coef = np.linalg.lstsq(np.c_[np.ones(use.sum()), A[use]], c[use], rcond=None)[0]
            np.save(f, coef[1:])
        a = np.load(f)
        yy, xx = np.mgrid[0:1200, 0:1928]
        r2 = ((xx - self.K[0, 2]) ** 2 + (yy - self.K[1, 2]) ** 2) / 1e6
        return np.exp(-np.minimum(a[0] * r2 + a[1] * r2 ** 2, 0)).astype(np.float32)

    def load(self, k, classes, erode=7, raw=False):
        """Bild (float RGB, vignettierungskorrigiert) und Maske der gewuenschten Klassen, Raender abgezogen."""
        f = self.items[k]["file"]
        im = cv2.imread(str(EXTRACT / "images" / f))[:, :, ::-1].astype(np.float32)
        lab = cv2.imread(str(CLEAN / "labels" / (f[:-4] + ".png")), cv2.IMREAD_UNCHANGED)[..., 0]
        if not raw:
            if not hasattr(self, "_v"):
                self._v = self.vignette()[..., None]
            im = im * self._v
        m = np.isin(lab, classes).astype(np.uint8)
        return im, cv2.erode(m, np.ones((erode, erode), np.uint8)), lab

    def project(self, k, p):
        """Weltpunkte (N,3) -> Pixel (float32) und Tiefe."""
        q = apply(self.Ti[k], p)
        return camera_pixels(q, self.f, self.c, self.k1).astype(np.float32), q[:, 2]

    @staticmethod
    def sample(im, mask, u):
        x, y = u[:, 0].reshape(1, -1), u[:, 1].reshape(1, -1)
        n = 32000                                     # remap erlaubt hoechstens 32767 Spalten
        pad = (-x.shape[1]) % n
        x = np.pad(x, ((0, 0), (0, pad)), constant_values=-9).reshape(-1, n)
        y = np.pad(y, ((0, 0), (0, pad)), constant_values=-9).reshape(-1, n)
        c = cv2.remap(im, x, y, cv2.INTER_LINEAR).reshape(-1, 3)
        m = cv2.remap(mask, x, y, cv2.INTER_NEAREST).reshape(-1)
        e = len(m) - pad
        return c[:e], m[:e] > 0
