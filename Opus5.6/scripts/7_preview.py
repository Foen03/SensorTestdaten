"""Vorschaubilder aus der fertigen USD: Foto gegen Rendering an der Originalpose sowie Uebersichten.

Einfaches Rasterrendering (VTK) ohne Schatten; in Isaac Sim sieht die Szene durch Raytracing besser aus.
"""
import collections
import sys

import cv2
import pyvista as pv
from pxr import UsdGeom

from common import *
from usd_load import load

pv.OFF_SCREEN = True
OUTDIR = OUT / "previews"


def build(parts, size):
    pl = pv.Plotter(off_screen=True, window_size=size, lighting="none")
    pl.set_background((232, 236, 240))
    groups = collections.defaultdict(list)
    for q in parts:
        groups[(q["tex"], q["color"])].append(q)
    for (tex, col), qs in groups.items():
        k, P, F, T = 0, [], [], []
        for q in qs:
            P.append(q["p"]), F.append(q["f"] + k)
            k += len(q["p"])
            if tex:
                T.append(q["uv"])
        F = np.concatenate(F)
        m = pv.PolyData(np.concatenate(P), np.c_[np.full(len(F), 3), F].ravel())
        if tex:
            m.active_texture_coordinates = np.concatenate(T)
            t = pv.Texture(cv2.imread(tex)[:, :, ::-1])
            pal = "palette" in tex
            t.SetInterpolate(not pal)
            t.SetMipmap(not pal)
            pl.add_mesh(m, texture=t, ambient=.55, diffuse=.5, specular=0)
        else:
            c = np.asarray(col)
            srgb = np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)
            pl.add_mesh(m, color=srgb, ambient=.5, diffuse=.6, specular=.1)
    for d, i in (((.3, .4, 1), .75), ((-.6, -.3, .5), .35), ((0, 0, -1), .15)):
        pl.add_light(pv.Light(position=tuple(100 * np.array(d)), focal_point=(0, 0, 0), intensity=i, light_type="scene light"))
    return pl


def shoot(pl, M, K, w, h):
    """M: USD-Kamera (-Z voraus, +Y oben) -> Welt."""
    c, f, u = M[:3, 3], -M[:3, 2], M[:3, 1]
    pl.camera.position, pl.camera.focal_point, pl.camera.up = tuple(c), tuple(c + f * 10), tuple(u)
    pl.camera.view_angle = float(np.degrees(2 * np.arctan(h / 2 / K[1, 1])))
    pl.camera.clipping_range = (.2, 400)
    pl.camera.SetWindowCenter(-2 * (K[0, 2] - w / 2) / w, 2 * (K[1, 2] - h / 2) / h)
    pl.render()
    return cv2.resize(pl.screenshot(return_img=True)[:, :, ::-1], (w // 2, h // 2), interpolation=cv2.INTER_AREA)


def main():
    OUTDIR.mkdir(exist_ok=True)
    stage, parts = load(USD / "scene.usda")
    cal = load_json(EXTRACT / "calibration.json")
    _, f, c, k1 = load_camera()
    w, h = cal["image_size"]
    cam = UsdGeom.Camera(stage.GetPrimAtPath("/World/EgoRig/pylon_camera"))
    win = cam.GetCamera(0).frustum.GetWindow()                   # Lochkamera, wie sie in der USD steht
    (x0, y0), (x1, y1) = win.GetMin(), win.GetMax()
    K = np.array([[w / (x1 - x0), 0, -x0 * w / (x1 - x0)], [0, h / (y1 - y0), y1 * h / (y1 - y0)], [0, 0, 1]])
    yy, xx = np.mgrid[0:h, 0:w]                                  # Foto auf diese Kamera umrechnen
    ray = np.c_[(xx.ravel() - K[0, 2]) / K[0, 0], (yy.ravel() - K[1, 2]) / K[1, 1], np.ones(h * w)]
    remap = camera_pixels(ray, f, c, k1).reshape(h, w, 2).astype("f4")
    pl = build(parts, (int(w / 2 * K[1, 1] / K[0, 0]), h // 2))
    imgs, S = load_json(EXTRACT / "images.json"), Scans()
    for k in [int(x) for x in sys.argv[1:]] or [64, 100, 190, 300, 400]:
        tc = np.interp(imgs[k]["t"], S.stamp + .043, np.arange(len(S))) * CODES_PER_SCAN
        M = np.array(cam.ComputeLocalToWorldTransform(float(tc))).T
        r = shoot(pl, M, K, w, h)
        photo = cv2.remap(cv2.imread(str(EXTRACT / "images" / imgs[k]["file"])), remap, None, cv2.INTER_LINEAR)
        row = np.hstack([cv2.resize(photo, (w // 2, h // 2), interpolation=cv2.INTER_AREA), r])
        cv2.imwrite(str(OUTDIR / f"photo_vs_usd_{k:03d}.jpg"), row, [cv2.IMWRITE_JPEG_QUALITY, 88])
    # Uebersicht schraeg von oben
    for name, pos, foc in (("overview_south", (-20, -62, 48), (6, 26, 0)), ("overview_north", (62, 98, 46), (4, 30, 0))):
        pl.camera.SetWindowCenter(0, 0)
        pl.camera.position, pl.camera.focal_point, pl.camera.up, pl.camera.view_angle = pos, foc, (0, 0, 1), 48
        pl.camera.clipping_range = (1, 600)
        pl.render()
        cv2.imwrite(str(OUTDIR / f"{name}.jpg"), pl.screenshot(return_img=True)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("Vorschaubilder:", ", ".join(sorted(x.name for x in OUTDIR.glob("*.jpg"))))


if __name__ == "__main__":
    main()
