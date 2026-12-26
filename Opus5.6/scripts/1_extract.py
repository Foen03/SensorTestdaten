"""Schritt 1: Sensordaten aus der MCAP lesen (parallel ueber Zeitabschnitte).

Aufruf: 1_extract.py [lidar|images]   (ohne Argument: beides nacheinander)
Ergebnis in 1_extracted/: LiDAR-Punkte, INS-Trajektorie, IMU, Kalibrierung und
entzerrte Farbbilder (jedes n-te Bild) mit verpixelten Kennzeichen.
"""
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from common import *

IMAGE_EVERY = 5     # 20 Hz -> 4 Hz, ca. alle 0,4 m ein Bild
WORKERS = int(os.environ.get("WORKERS", 8))


def reader():
    return make_reader(open(MCAP, "rb"), decoder_factories=[DecoderFactory()])


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def lidar_part(span):
    out = []
    for *_, m, d in reader().iter_decoded_messages(topics=[LIDAR], start_time=span[0], end_time=span[1]):
        a = np.frombuffer(d.data, POINT)
        a = a[np.isfinite(a["x"]) & ((a["x"] != 0) | (a["y"] != 0))]
        h = stamp(d.header)
        out.append((h, np.c_[a["x"], a["y"], a["z"]].astype("f4"),
                    np.clip(a["i"], 0, 255).astype("u1"),
                    np.round((a["t"] - h) * 1e6).astype("i4")))
    return out


def image_part(args):
    span, wanted, K, D, Knew, size = args
    from open_image_models import LicensePlateDetector
    cv2.setNumThreads(1)
    det = LicensePlateDetector(detection_model="yolo-v9-t-640-license-plate-end2end",
                               providers=["CPUExecutionProvider"], conf_thresh=0.15)
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, Knew, size, cv2.CV_16SC2)
    factory, res = DecoderFactory(), []
    for sch, _, m in reader().iter_messages(topics=[IMAGE], start_time=span[0], end_time=span[1]):
        sec, nsec = struct.unpack_from("<iI", m.data, 4)
        key = sec * 1000 + round(nsec / 1e6)
        if key not in wanted:
            continue
        d = factory.decoder_for("cdr", sch)(m.data)
        bayer = np.frombuffer(d.data, np.uint8).reshape(d.height, d.step)[:, :d.width]
        img = cv2.remap(cv2.cvtColor(bayer, cv2.COLOR_BayerRGGB2BGR), m1, m2, cv2.INTER_LINEAR)
        boxes = []
        # ganzes Bild plus zwei vergroesserte Ausschnitte, damit ferne Schilder nicht durchrutschen
        for x0, x1 in ((0, size[0]), (0, 1060), (868, size[0])):
            for r in det.predict(img[:, x0:x1]):
                b = r.bounding_box
                boxes.append((b.x1 + x0, b.y1, b.x2 + x0, b.y2))
        for x1, y1, x2, y2 in boxes:
            px, py = int(0.15 * (x2 - x1)) + 2, int(0.2 * (y2 - y1)) + 2
            x1, y1 = max(int(x1) - px, 0), max(int(y1) - py, 0)
            x2, y2 = min(int(x2) + px, size[0]), min(int(y2) + py, size[1])
            roi = img[y1:y2, x1:x2]
            if roi.size:
                roi[:] = cv2.resize(cv2.resize(roi, (3, 2), interpolation=cv2.INTER_AREA),
                                    (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        name = f"{key - T0_MS:06d}.jpg"
        cv2.imwrite(str(EXTRACT / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        res.append((sec + nsec * 1e-9, name, len(boxes)))
    return res


T0_MS = 1794054899 * 1000


def camera_model(r):
    *_, info = next(r.iter_decoded_messages(topics=[CAMINFO]))
    K, D, size = np.reshape(info.k, (3, 3)), np.array(info.d), (info.width, info.height)
    return K, D, size, cv2.getOptimalNewCameraMatrix(K, D, size, 0)[0]


def extract_poses(r):
    tf = {}
    for *_, d in r.iter_decoded_messages(topics=["/tf_static"]):
        for x in d.transforms:
            a, q = x.transform.translation, x.transform.rotation
            tf[f"{x.header.frame_id}->{x.child_frame_id}"] = {
                "t": [a.x, a.y, a.z], "q_xyzw": [q.x, q.y, q.z, q.w]}
    ins, vel, imu, acc = [], [], [], []
    for _, c, _, d in r.iter_decoded_messages(topics=[INSPVA, INSPVAX, IMU_RAW]):
        t = stamp(d.header)
        if c.topic == INSPVA:
            ins.append([t, d.latitude, d.longitude, d.height, d.roll, d.pitch, d.azimuth, d.status.status])
            vel.append([d.east_velocity, d.north_velocity, d.up_velocity])
        elif c.topic == INSPVAX:
            acc.append([t, d.latitude_stdev, d.longitude_stdev, d.height_stdev,
                        d.roll_stdev, d.pitch_stdev, d.azimuth_stdev, d.pos_type.type])
        else:
            w, a = d.angular_velocity, d.linear_acceleration
            imu.append([t, w.x, w.y, w.z, a.x, a.y, a.z])
    ins = np.array(ins)
    origin = ins[0, 1:4]
    T = np.zeros((len(ins), 4, 4))
    T[:, 3, 3] = 1
    T[:, :3, :3] = span_attitude(ins[:, 4], ins[:, 5], ins[:, 6]).as_matrix()
    T[:, :3, 3] = enu(ins[:, 1], ins[:, 2], ins[:, 3], origin)
    np.savez(EXTRACT / "ins.npz", t=ins[:, 0], T=T, vel_enu=np.array(vel), status=ins[:, 7],
             std=np.array(acc), imu=np.array(imu))
    K, D, size, Knew = camera_model(r)
    save_json(EXTRACT / "calibration.json", {
        "tf_static": tf, "image_size": size, "K_raw": K, "distortion": D, "K_rectified": Knew,
        "origin_lat_lon_ellipsoidal_height": origin})


def main():
    t0 = time.time()
    (EXTRACT / "images").mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or ["lidar", "images"]
    r = reader()
    st = r.get_summary().statistics
    edges = np.linspace(st.message_start_time, st.message_end_time + 1, 3 * WORKERS + 1).astype(np.int64)
    spans = [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]
    if "lidar" in todo:
        with ProcessPoolExecutor(WORKERS) as ex:
            job = ex.map(lidar_part, spans)
            extract_poses(r)
            parts = [s for p in job for s in p]
        n = np.array([len(p[1]) for p in parts])
        np.savez(EXTRACT / "scan_index.npz", start=np.r_[0, np.cumsum(n)], stamp=[p[0] for p in parts])
        for k, name in ((1, "xyz"), (2, "intensity"), (3, "dt_us")):
            np.save(EXTRACT / f"scan_{name}.npy", np.concatenate([p[k] for p in parts]))
        print(f"LiDAR: {len(n)} Scans, {n.sum() / 1e6:.1f} Mio Punkte, {time.time() - t0:.0f} s", flush=True)
    if "images" in todo:
        K, D, size, Knew = camera_model(r)
        stamps = [sec * 1000 + round(ns / 1e6) for sec, ns in
                  (struct.unpack_from("<iI", m.data, 4) for *_, m in r.iter_messages(topics=[CAMINFO]))]
        wanted = set(stamps[::IMAGE_EVERY])
        with ProcessPoolExecutor(WORKERS) as ex:
            im = sorted(x for p in ex.map(image_part, [(s, wanted, K, D, Knew, size) for s in spans]) for x in p)
        save_json(EXTRACT / "images.json", [{"t": a, "file": b, "plates": c} for a, b, c in im])
        print(f"Bilder: {len(im)}, Kennzeichen-Treffer {sum(x[2] for x in im)}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
