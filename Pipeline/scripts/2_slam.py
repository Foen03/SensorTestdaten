"""Schritt 2: LiDAR-Inertial-SLAM mit Loop Closure und Extrinsik-Schaetzung.

1. Je 1 s Fahrt wird ein Submap gebaut (Scans mit der INS-Relativbewegung entzerrt).
2. Alle Submap-Paare mit genug Ueberlappung werden per GICP registriert, also
   zeitliche Nachbarn und Loop Closures gleichermassen.
3. Ein Posegraph (GTSAM, robuste Kerne) gleicht alle Messungen aus.
4. Aus dem Vergleich LiDAR- gegen INS-Bewegung folgt die LiDAR-Extrinsik (Hand-Auge)
   samt Zeitversatz. Danach beginnt 1. mit besserer Kalibrierung von vorn.
5. Endergebnis: glatte 50-Hz-Trajektorie = INS-Bewegung + SLAM-Korrektur.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import gtsam
import small_gicp
from scipy.optimize import least_squares

from common import *

WINDOW = 1.0            # s je Submap
MIN_R, MAX_R = 2.0, 70.0
VOXEL = 0.20
THREADS = int(os.environ.get("WORKERS", 8))
SOURCE_POINTS = 12000   # Zufallsauswahl der Quellpunkte je Registrierung
MAX_PAIRS = 900


def tf_chain():
    """Startwerte aus /tf_static, ausgedrueckt im INS-Frame.

    INSPVA liefert Position und Lage der IMU (Achsen nominell um 90 Grad auf FLU gedreht), nicht
    die von base_link: Lotrichtung im Stand und geschaetzter Hebelarm bestaetigen das.
    """
    c = load_json(EXTRACT / "calibration.json")["tf_static"]
    f = lambda k: se3(Rotation.from_quat(c[k]["q_xyzw"]), c[k]["t"])
    T_ins_imu = se3(Rotation.from_euler("y", 90, degrees=True), [0, 0, 0])
    T_ins_cam = T_ins_imu @ f("imu_link->pylon_camera")
    return T_ins_cam @ f("pylon_camera->rslidar"), T_ins_cam, T_ins_imu @ inv(f("base_link->imu_link"))


def small_gicp_subset(cloud, idx):
    """Teilmenge einer Punktwolke mit den Kovarianzen der dichten Wolke."""
    idx = idx[idx < cloud.size()]
    c = small_gicp.PointCloud(np.asarray(cloud.points())[idx])
    if hasattr(c, "set_covs"):
        c.set_covs(np.asarray(cloud.covs())[idx])
    else:
        small_gicp.estimate_covariances(c, num_neighbors=10, num_threads=1)
    return c


class Submaps:
    def __init__(self, scans, traj, T_base_lidar, dt):
        t0, t1 = scans.stamp[0] + 0.05, scans.stamp[-1]
        self.t = np.arange(t0 + WINDOW / 2, t1, WINDOW)
        mid = scans.stamp + 0.043
        shifted = Trajectory(traj.t - dt, traj.T)      # INS-Zeit -> LiDAR-Zeit

        def build(tc):
            pts = []
            for i in np.where(abs(mid - tc) <= WINDOW / 2)[0]:
                p, _, t = scans[i]
                r = np.linalg.norm(p, axis=1)
                ok = (r > MIN_R) & (r < MAX_R)
                pts.append(deskew(p[ok], t[ok], shifted, T_base_lidar, tc))
            pts = np.concatenate(pts)
            pts, n = voxel_down(pts, VOXEL)
            pts = pts[n >= 2]                           # Einzelpunkte sind meist Rauschen
            prep = lambda q, k: small_gicp.preprocess_points(q, downsampling_resolution=0.05, num_neighbors=k, num_threads=1)
            cloud, tree = prep(pts, 15)
            sub = np.random.default_rng(0).permutation(len(pts))[:SOURCE_POINTS]
            return pts, cloud, tree, small_gicp_subset(cloud, sub)

        with ThreadPoolExecutor(THREADS) as ex:
            self.pts, self.cloud, self.tree, self.src = zip(*ex.map(build, self.t))
        self.ins = shifted(self.t)

    def __len__(self):
        return len(self.t)


def candidates(sm, B, min_overlap):
    """Paare, deren 1-m-Voxel sich unter den aktuellen Posen genug ueberdecken."""
    sets = [np.unique(voxel_ids(apply(T, p[p[:, 2] > -10]), 1.0)) for T, p in zip(B, sm.pts)]
    out = []
    for i in range(len(sm)):
        for j in range(i + 1, len(sm)):
            if np.linalg.norm(B[i][:3, 3] - B[j][:3, 3]) > 60:
                continue
            ov = np.intersect1d(sets[i], sets[j], assume_unique=True).size / min(len(sets[i]), len(sets[j]))
            if j == i + 1 or ov > min_overlap:
                out.append((i, j, ov))
    near = [p for p in out if p[1] - p[0] <= 3]
    far = [p for p in out if p[1] - p[0] > 3]
    pick = np.random.default_rng(1).permutation(len(far))[:max(MAX_PAIRS - len(near), 0)]
    return near + [far[k] for k in pick]


def register(sm, B, pairs, dist):
    def one(p):
        i, j, ov = p
        T0 = inv(B[i]) @ B[j]
        r = small_gicp.align(sm.cloud[i], sm.src[j], sm.tree[i], T0, registration_type="GICP",
                             max_correspondence_distance=dist, num_threads=1, max_iterations=30)
        # Inlier-Anteil relativ zur moeglichen Ueberlappung und Korrektur gegen die Startpose
        d = inv(T0) @ r.T_target_source
        return (i, j, r.T_target_source, r.H, r.num_inliers / sm.src[j].size(), r.error / max(r.num_inliers, 1),
                np.linalg.norm(d[:3, 3]), np.degrees(Rotation.from_matrix(d[:3, :3]).magnitude()), r.converged)

    with ThreadPoolExecutor(THREADS) as ex:
        return list(ex.map(one, pairs))


def noise(H, scale=30.0, floor_r=np.radians(0.02), floor_t=0.01):
    C = scale * np.linalg.inv(H + 1e-3 * np.eye(6)) + np.diag([floor_r ** 2] * 3 + [floor_t ** 2] * 3)
    return gtsam.noiseModel.Gaussian.Covariance(C)


def optimize(B0, edges, ins=None, std=None, iters=50):
    """Posegraph. Ohne ins: reine LiDAR-Loesung (nur Pose 0 fixiert)."""
    g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
    for k, T in enumerate(B0):
        v.insert(k, gtsam.Pose3(T))
    huber = gtsam.noiseModel.mEstimator.Cauchy.Create(2.0)
    for i, j, Z, H, *_ in edges:
        g.add(gtsam.BetweenFactorPose3(i, j, gtsam.Pose3(Z), gtsam.noiseModel.Robust.Create(huber, noise(H))))
    if ins is None:
        g.add(gtsam.PriorFactorPose3(0, gtsam.Pose3(B0[0]), gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)))
    else:
        rel = gtsam.noiseModel.Diagonal.Sigmas(np.r_[[np.radians(0.015)] * 3, [0.008] * 3])
        for k in range(len(ins) - 1):
            g.add(gtsam.BetweenFactorPose3(k, k + 1, gtsam.Pose3(inv(ins[k]) @ ins[k + 1]), rel))
        for k in range(len(ins)):
            s = np.r_[np.radians([0.03, 0.03, 0.3]), std[k] * 5]    # GNSS-Fehler sind zeitlich korreliert
            g.add(gtsam.PriorFactorPose3(k, gtsam.Pose3(ins[k]), gtsam.noiseModel.Diagonal.Sigmas(s)))
    p = gtsam.LevenbergMarquardtParams()
    p.setMaxIterations(iters)
    res = gtsam.LevenbergMarquardtOptimizer(g, v, p).optimize()
    B = np.array([res.atPose3(k).matrix() for k in range(len(B0))])
    r = np.array([np.r_[np.degrees(Rotation.from_matrix(E[:3, :3]).magnitude()), np.linalg.norm(E[:3, 3])]
                  for E in (inv(Z) @ inv(B[i]) @ B[j] for i, j, Z, *_ in edges)])
    return B, r


def hand_eye(traj, t, B, dt0):
    """Korrektur dX (base) und Zeitversatz aus Relativbewegungen: T_ij dX = dX B_ij."""
    pairs = [(i, i + k) for k in (2, 4, 7, 11, 16) for i in range(len(t) - k)]
    i, j = np.array(pairs).T
    Bij = inv(B[i]) @ B[j]
    # relative Zeit: bei Unix-Zeit (1.8e9 s) verschwindet die Ableitungs-Schrittweite in der Rundung
    rel, t = Trajectory(traj.t - t[0], traj.T), t - t[0]

    def res(x):
        dX = se3(Rotation.from_rotvec(x[:3]), x[3:6])
        T = rel(t + dt0 + x[6])
        E = inv(dX @ Bij) @ (inv(T[i]) @ T[j]) @ dX
        rot = Rotation.from_matrix(E[:, :3, :3]).as_rotvec()
        w = np.r_[(rot / np.radians(0.05)).ravel(), (E[:, :3, 3] / 0.03).ravel()]
        return np.r_[w, x[5] / 0.001]                   # z ist bei ebener Fahrt nicht beobachtbar

    s = least_squares(res, np.zeros(7), loss="soft_l1", x_scale=[.01] * 3 + [.05] * 3 + [.01])
    cov = np.linalg.inv(s.jac.T @ s.jac) * max(1, 2 * s.cost / len(s.fun)) * 11   # 5 ueberlappende Basen
    return s.x, np.sqrt(np.diag(cov))


def main():
    t_start = time.time()
    SLAM.mkdir(exist_ok=True)
    scans = Scans()
    z = np.load(EXTRACT / "ins.npz")
    traj = Trajectory(z["t"], z["T"])
    X, T_ins_cam, T_ins_base = tf_chain()
    X_tf, dt, B, log = X.copy(), 0.0, None, []
    log_t = lambda s: print(f"[{time.time() - t_start:5.1f} s] {s}", flush=True)

    # (Suchradius, noetige Ueberlappung, minimaler Inlier-Anteil)
    for it, (dist, ov, inl) in enumerate([(2.0, .45, .35), (1.0, .40, .35), (0.5, .35, .30)]):
        sm = Submaps(scans, traj, X, dt)
        B = sm.ins if B is None else B
        pairs = candidates(sm, B, ov)
        edges = [e for e in register(sm, B, pairs, dist) if e[4] > inl and e[8]]
        loops = sum(e[1] - e[0] > 10 for e in edges)
        B, r = optimize(B, edges)
        good = np.median(r, axis=0)
        x, sx = hand_eye(traj, sm.t, B, dt)
        dX = se3(Rotation.from_rotvec(x[:3]), x[3:6])
        X, dt = dX @ X, dt + x[6]
        e = Rotation.from_matrix(X[:3, :3] @ X_tf[:3, :3].T).as_euler("xyz", degrees=True)
        log_t(f"Runde {it}: {len(sm)} Submaps, {len(pairs)} Paare, {len(edges)} akzeptiert ({loops} Loops), "
              f"Restfehler Median {good[0]:.3f} Grad / {good[1] * 100:.1f} cm")
        log_t(f"   Extrinsik-Abweichung zur TF: roll {e[0]:+.3f} pitch {e[1]:+.3f} yaw {e[2]:+.3f} Grad, "
              f"xyz {np.round(X[:3, 3] - X_tf[:3, 3], 3)} m, dt {dt * 1e3:+.1f} ms; "
              f"1-sigma {np.round(np.degrees(sx[:3]), 3)} Grad {np.round(sx[3:5], 3)} m {sx[6] * 1e3:.1f} ms")
        B = B @ inv(dX)                                   # Posen auf die neue Kalibrierung umrechnen
        log.append({"round": it, "submaps": len(sm), "pairs": len(pairs), "edges": len(edges), "loops": loops,
                    "median_residual_deg": good[0], "median_residual_m": good[1], "rpy_vs_tf_deg": e,
                    "xyz_vs_tf_m": X[:3, 3] - X_tf[:3, 3], "dt_s": dt})

    # Endausgleich mit INS: Georeferenz, Roll/Nick und glatte Kurzzeitbewegung
    sm = Submaps(scans, traj, X, dt)
    std = np.stack([np.interp(sm.t, z["std"][:, 0], z["std"][:, k]) for k in (2, 1, 3)], 1)
    B, _ = optimize(sm.ins, [e for e in edges], sm.ins, std)
    for dist in (0.4, 0.3):
        edges = [e for e in register(sm, B, candidates(sm, B, .30), dist) if e[4] > .25 and e[8]]
        B, r = optimize(B, edges, sm.ins, std)
    log_t(f"Endausgleich: {len(edges)} Kanten ({sum(e[1] - e[0] > 10 for e in edges)} Loops), Restfehler Median "
          f"{np.median(r[:, 0]):.3f} Grad / {np.median(r[:, 1]) * 100:.1f} cm, 90 % < {np.percentile(r[:, 1], 90) * 100:.1f} cm")

    # Korrektur map<-ins an den Knoten bestimmen und ueber die Zeit interpolieren
    corr = Trajectory(sm.t, B @ inv(sm.ins))
    t50 = z["t"] - dt                                     # in LiDAR-/Kamerazeit
    T50 = corr(t50) @ z["T"]
    d = np.linalg.norm(B[:, :3, 3] - sm.ins[:, :3, 3], axis=1)
    log_t(f"Korrektur gegen INS: Median {np.median(d) * 100:.0f} cm, max {d.max() * 100:.0f} cm")
    np.savez(SLAM / "trajectory.npz", t=t50, T=T50, T_ins_lidar=X, T_ins_cam_tf=T_ins_cam, T_ins_base_tf=T_ins_base, node_t=sm.t, node_T=B,
             node_ins=sm.ins)
    save_json(SLAM / "slam_log.json", {"rounds": log, "final_edges": len(edges), "time_offset_s": dt,
                                       "T_ins_lidar": X, "T_ins_lidar_tf": X_tf,
                                       "correction_vs_ins_m": {"median": np.median(d), "max": d.max()},
                                       "final_residual_m": {"median": np.median(r[:, 1]), "p90": np.percentile(r[:, 1], 90)}})


if __name__ == "__main__":
    main()
