"""Gemeinsame Pfade und Geometrie-Hilfen fuer die Pipeline MCAP -> USD.

Koordinaten
-----------
map   : lokales ENU (x=Ost, y=Nord, z=oben), Meter, Ursprung = erste INS-Position
ins   : Pose aus INSPVA, d.h. IMU-Position mit FLU-Achsen (x=vorn, y=links, z=oben)
base  : base_link laut /tf_static (gegen ins um ca. 1,5 Grad und 35 cm versetzt)
lidar : rslidar (Sensor kopfueber montiert)
cam   : pylon_camera, optisches Frame (x=rechts, y=unten, z=vorn)
T_a_b bedeutet: Punkt in b -> Punkt in a.
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("PIPELINE_OUT", ROOT / "runs" / "manual")).resolve()
MCAP = Path(os.environ.get("MCAP", ROOT / "data" / "input.mcap"))
EXTRACT = OUT / "1_extracted"
SLAM = OUT / "2_slam"
CLEAN = OUT / "3_clean"
GEOM = OUT / "4_geometry"
USD = OUT / "5_usd"

LIDAR = "/rslidar_points"
IMAGE = "/my_camera/pylon_ros2_camera_node/image_raw"
CAMINFO = "/my_camera/pylon_ros2_camera_node/camera_info"
INSPVA = "/novatel/oem7/inspva"
INSPVAX = "/novatel/oem7/inspvax"
IMU_RAW = "/novatel/oem7/imu/data_raw"

POINT = np.dtype({"names": ["x", "y", "z", "i", "ring", "t"],
                  "formats": ["f4", "f4", "f4", "f4", "u2", "f8"],
                  "offsets": [0, 4, 8, 12, 16, 18], "itemsize": 26})


def se3(R, t):
    T = np.eye(4)
    T[:3, :3] = R.as_matrix() if isinstance(R, Rotation) else R
    T[:3, 3] = t
    return T


def inv(T):
    Ri = np.swapaxes(T[..., :3, :3], -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = Ri
    out[..., :3, 3] = -np.einsum("...ij,...j->...i", Ri, T[..., :3, 3])
    out[..., 3, 3] = 1
    return out


def apply(T, p):
    return p @ T[:3, :3].T + T[:3, 3]


# --- Kamera -----------------------------------------------------------------
def camera_pixels(q, f, c, k1=0.0):
    """Punkte im Kamerarahmen -> Pixel im entzerrten Bild (Lochkamera plus Restverzeichnung k1)."""
    n = q[:, :2] / np.maximum(q[:, 2], 1e-3)[:, None]
    r2 = (n ** 2).sum(1)
    return n * (1 + k1 * np.where(r2 < 2, r2, 0))[:, None] * f + c        # r2 >= 2 liegt immer ausserhalb des Bilds


CODES_PER_SCAN = 6      # USD-Zeitcodes je LiDAR-Scan: 60 Zeitcodes/s wie in Isaac Sim ueblich, Scans kommen mit 10 Hz


def load_camera():
    """Verfeinerte Kalibrierung aus Schritt 2b: T_cam_lidar, f, c, k1."""
    m = load_json(SLAM / "camera_calibration.json")
    return np.array(m["T_cam_lidar"]), np.array(m["f"]), np.array(m["c"]), float(m["k1"])


# --- WGS84 -> lokales ENU ---------------------------------------------------
_A, _E2 = 6378137.0, 6.69437999014e-3


def ecef(lat, lon, h):
    la, lo = np.radians(lat), np.radians(lon)
    n = _A / np.sqrt(1 - _E2 * np.sin(la) ** 2)
    return np.stack([(n + h) * np.cos(la) * np.cos(lo),
                     (n + h) * np.cos(la) * np.sin(lo),
                     (n * (1 - _E2) + h) * np.sin(la)], -1)


def enu(lat, lon, h, origin):
    la, lo = np.radians(origin[0]), np.radians(origin[1])
    R = np.array([[-np.sin(lo), np.cos(lo), 0],
                  [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                  [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])
    return (ecef(lat, lon, h) - ecef(*origin)) @ R.T


def span_attitude(roll, pitch, azimuth):
    """NovAtel SPAN (Fahrzeug x=rechts, y=vorn, z=oben) -> Rotation map<-base (FLU)."""
    r = Rotation.from_euler("ZXY", np.c_[-np.asarray(azimuth), pitch, roll], degrees=True)
    rfu_from_flu = Rotation.from_matrix([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    return r * rfu_from_flu


class Trajectory:
    """Posen T_map_x(t) mit SLERP/linearer Interpolation."""

    def __init__(self, t, T):
        self.t, self.T = np.asarray(t), np.asarray(T)
        self._s = Slerp(self.t, Rotation.from_matrix(self.T[:, :3, :3]))

    def __call__(self, t):
        t = np.clip(np.atleast_1d(t), self.t[0], self.t[-1])
        T = np.zeros((len(t), 4, 4))
        T[:, 3, 3] = 1
        T[:, :3, :3] = self._s(t).as_matrix()
        for k in range(3):
            T[:, k, 3] = np.interp(t, self.t, self.T[:, k, 3])
        return T


class Scans:
    """Memory-Map auf alle LiDAR-Punkte. scan(i) -> xyz (lidar-Frame), Intensitaet, Zeit."""

    def __init__(self):
        self.meta = np.load(EXTRACT / "scan_index.npz")
        self.start, self.stamp = self.meta["start"], self.meta["stamp"]
        self.xyz = np.load(EXTRACT / "scan_xyz.npy", mmap_mode="r")
        self.inten = np.load(EXTRACT / "scan_intensity.npy", mmap_mode="r")
        self.dt = np.load(EXTRACT / "scan_dt_us.npy", mmap_mode="r")

    def __len__(self):
        return len(self.stamp)

    def __getitem__(self, i):
        a, b = self.start[i], self.start[i + 1]
        return (np.asarray(self.xyz[a:b], "f8"), np.asarray(self.inten[a:b]),
                self.stamp[i] + np.asarray(self.dt[a:b], "f8") * 1e-6)


def deskew(xyz, t, traj, T_base_lidar, t_ref, nbins=30):
    """Punkte (lidar) mit der Eigenbewegung in das base-Frame zum Zeitpunkt t_ref bringen."""
    p = apply(T_base_lidar, xyz)
    edges = np.linspace(t.min(), t.max() + 1e-6, nbins + 1)
    k = np.clip(np.searchsorted(edges, t, "right") - 1, 0, nbins - 1)
    T = inv(traj(t_ref))[0] @ traj((edges[1:] + edges[:-1]) / 2)
    return np.einsum("nij,nj->ni", T[k, :3, :3], p) + T[k, :3, 3]


def voxel_ids(p, size):
    q = np.floor(np.asarray(p) / size).astype(np.int64) + (1 << 20)
    return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]


def voxel_down(p, size, *extra):
    """Mittelpunkt je Voxel; extra-Spalten werden gemittelt."""
    ids = voxel_ids(p, size)
    _, inv_, n = np.unique(ids, return_inverse=True, return_counts=True)
    out = [np.stack([np.bincount(inv_, p[:, k]) / n for k in range(3)], 1)]
    for e in extra:
        out.append(np.bincount(inv_, np.asarray(e, "f8")) / n)
    return (*out, n) if extra else (out[0], n)


def load_json(p):
    return json.loads(Path(p).read_text())


def save_json(p, d):
    Path(p).write_text(json.dumps(d, indent=2, ensure_ascii=False,
                                  default=lambda o: np.asarray(o).tolist()))
