"""SYNTHETIC sanity check of the geometry pipeline (NOT real-world results).

A virtual pinhole camera looks over ground with known geometry. We simulate
clicked calibration landmarks (with click noise in both views), a walking
target, detector bbox jitter, and then run the exact pipeline the real system
uses. Purpose: (1) verify the code is correct, (2) predict how error grows with
distance / camera height / number of calibration points, so the team knows what
to expect *before* recording real data. Every figure is labelled "simulated".

Run:  python scripts/simulate.py   -> results/sim_*.png, results/sim_summary.json
"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from geocam import GroundCalib, K_from_fov, measure, baseline_bbox_height, MapTracker

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
W, Hh = 1920, 1080
K = K_from_fov(W, Hh, 66.0)          # typical phone main camera, video mode
F = K[0, 0]
E0, N0 = 650000.0, 6600000.0          # arbitrary SWEREF 99 TM-like origin
COLORS = ["#257de0", "#f47230", "#00b894"]


def terrain(x, y, amp):
    return amp * np.sin(2 * np.pi * x / 45) * np.sin(2 * np.pi * y / 60)


class Cam:
    def __init__(self, h, pitch_deg, heading_deg=0.0):
        p, yaw = math.radians(pitch_deg), math.radians(heading_deg)
        fwd = np.array([math.sin(yaw) * math.cos(p), math.cos(yaw) * math.cos(p), -math.sin(p)])
        right = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
        down = np.cross(fwd, right)
        self.R = np.vstack([right, down, fwd])
        self.C = np.array([0.0, 0.0, h])
        self.heading = heading_deg

    def project(self, X):
        Xc = (np.atleast_2d(X) - self.C) @ self.R.T
        uv = Xc @ K.T
        return uv[:, :2] / uv[:, 2:3], Xc[:, 2]


def ground_points(n, rmin, rmax, half_fov=28):
    r = np.sqrt(rng.uniform(rmin**2, rmax**2, n))
    a = np.radians(rng.uniform(-half_fov, half_fov, n))
    return np.c_[r * np.sin(a), r * np.cos(a)]


def make_calib(cam, k, amp, method="pnp", click_px=2.0, map_m=0.3, rmax=60):
    r = rng.uniform(4, rmax, k); a = np.radians(rng.uniform(-28, 28, k))
    xy = np.c_[r * np.sin(a), r * np.cos(a)]          # landmarks spread near->far
    X = np.c_[xy, terrain(xy[:, 0], xy[:, 1], amp)]
    uv, _ = cam.project(X)
    uv += rng.normal(0, click_px, uv.shape)
    mp = xy + rng.normal(0, map_m, xy.shape) + [E0, N0]
    if method == "pnp":
        return GroundCalib.fit_pnp(uv, mp, K, img_size=(W, Hh))
    return GroundCalib.fit(uv, mp, img_size=(W, Hh)).set_intrinsics(K)


def person_bbox(cam, xy, amp, h=1.75, jitter=3.0):
    z = terrain(xy[0], xy[1], amp)
    foot, _ = cam.project(np.array([xy[0], xy[1], z]))
    top, _ = cam.project(np.array([xy[0], xy[1], z + h]))
    w = F * 0.5 / np.linalg.norm(np.r_[xy, z] - cam.C)
    return np.array([top[0, 0] - w / 2, top[0, 1] + rng.normal(0, jitter),
                     foot[0, 0] + w / 2, foot[0, 1] + rng.normal(0, jitter)])


def run_errors(cam, k, amp, dists, trials=150, heading_err=5.0):
    keys = ["homography", "pnp", "base_person", "base_animal"]
    E = {m: {d: [] for d in dists} for m in keys + ["height"]}
    for _ in range(trials):
        cal = {"homography": make_calib(cam, k, amp, "h"), "pnp": make_calib(cam, k, amp, "pnp")}
        for d in dists:
            a = math.radians(rng.uniform(-20, 20))
            xy = np.array([d * math.sin(a), d * math.cos(a)]); truth = xy + [E0, N0]
            for prior_sd, key in [(0.04, "base_person"), (0.15, "base_animal")]:
                th = 1.75 * rng.normal(1, prior_sd)      # true size varies around the prior
                b = person_bbox(cam, xy, amp, h=th)
                if key == "base_person":
                    for m in ["homography", "pnp"]:
                        r = measure(cal[m], b)
                        E[m][d].append(math.hypot(r["E"] - truth[0], r["N"] - truth[1]))
                        if m == "pnp": E["height"][d].append(abs(r["height_m"] - th))
                bE, bN, _ = baseline_bbox_height(b, F, E0, N0, cam.heading + rng.normal(0, heading_err), W / 2, 1.75)
                E[key][d].append(math.hypot(bE - truth[0], bN - truth[1]))
    return {m: {d: [float(np.median(v)), float(np.percentile(v, 90))] for d, v in D.items()} for m, D in E.items()}


summary = {"NOTE": "SIMULATED data - geometry check and expectations, not real-world accuracy"}
dists = [5, 10, 20, 30, 40, 60, 80]
LBL = {"homography": "Homography (8 DOF, no camera model)", "pnp": "PnP (known FOV, 6 DOF)",
       "base_person": "Baseline: bbox height, size known +-4%", "base_animal": "Baseline: bbox height, size +-15% (animals)"}
STY = {"homography": (COLORS[1], "-o"), "pnp": (COLORS[0], "-o"), "base_person": ("#7a7a7a", "--s"), "base_animal": ("#3a3a3a", ":^")}

# --- 1. method comparison at 1.5 m ------------------------------------------
cam = Cam(1.5, 5)
R1 = run_errors(cam, 6, 0.0, dists, trials=200)
summary["methods_cam1.5m_k6"] = R1
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for m in ["pnp", "homography", "base_person", "base_animal"]:
    c, st = STY[m]; ax.plot(dists, [R1[m][d][0] for d in dists], st, color=c, lw=2, ms=6, label=LBL[m])
ax.set_xlabel("True distance from camera (m)"); ax.set_ylabel("Median position error (m)")
ax.set_title("SIMULATED: position error vs distance (camera 1.5 m, 6 landmarks, flat ground)", fontsize=10)
ax.set_ylim(0, 12); ax.grid(alpha=0.25); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/sim_error_vs_distance.png", dpi=150); plt.close(fig)

# --- 2. mounting height (PnP) -------------------------------------------------
configs = [("1.0 m (low trail cam)", 1.0, 3), ("1.5 m (phone tripod)", 1.5, 5), ("4 m (pole / mast)", 4.0, 10)]
summary["pnp_by_height_k6"] = {}
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for i, (name, h, p) in enumerate(configs):
    r = run_errors(Cam(h, p), 6, 0.0, dists, trials=120)
    summary["pnp_by_height_k6"][name] = {"pnp": r["pnp"], "height_abs_err": r["height"]}
    ax.plot(dists, [r["pnp"][d][0] for d in dists], "-o", color=COLORS[i], lw=2, ms=6, label=f"Camera height {name}")
ax.set_xlabel("True distance from camera (m)"); ax.set_ylabel("Median position error (m)")
ax.set_title("SIMULATED: higher mounting = less error growth with distance (PnP, 6 landmarks)", fontsize=10)
ax.set_ylim(bottom=0); ax.grid(alpha=0.25); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/sim_error_by_mount_height.png", dpi=150); plt.close(fig)

# --- 3. number of landmarks ----------------------------------------------------
ks = [4, 5, 6, 8, 12, 16]
summary["error_vs_k_at_30m"] = {}
for k in ks:
    r = run_errors(cam, k, 0.0, [30], trials=200)
    summary["error_vs_k_at_30m"][k] = {"pnp": r["pnp"][30], "homography": r["homography"][30]}
fig, ax = plt.subplots(figsize=(6.5, 4))
for m in ["pnp", "homography"]:
    c, _ = STY[m]
    ax.plot(ks, [summary["error_vs_k_at_30m"][k][m][0] for k in ks], "-o", color=c, lw=2, ms=6, label=LBL[m] + " - median")
    ax.plot(ks, [summary["error_vs_k_at_30m"][k][m][1] for k in ks], "--o", color=c, lw=1.5, ms=5, label=LBL[m] + " - 90th pct")
ax.set_xlabel("Number of clicked calibration landmarks"); ax.set_ylabel("Position error at 30 m (m)")
ax.set_title("SIMULATED: how many landmarks to click? (camera 1.5 m)", fontsize=10)
ax.set_ylim(0, 10); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/sim_error_vs_k.png", dpi=150); plt.close(fig)

# --- 4. non-flat terrain --------------------------------------------------------
summary["terrain_bumps_pnp_k8"] = {}
for amp in [0.0, 0.25, 0.5, 1.0]:
    r = run_errors(cam, 8, amp, [10, 30, 60], trials=120)
    summary["terrain_bumps_pnp_k8"][f"+-{amp} m"] = r["pnp"]

# --- 5. pose recovery ---------------------------------------------------------------
fe, pe = [], []
for _ in range(100):
    c = make_calib(cam, 8, 0.0, "h")
    f_est = c.estimate_focal()
    if f_est: fe.append(abs(f_est - F) / F * 100)
    c = make_calib(cam, 8, 0.0, "pnp")
    pe.append(np.linalg.norm(c.camera_position - np.r_[E0, N0, 1.5]))
summary["pose"] = {"focal_from_H_median_pct_err": float(np.median(fe)),
                   "camera_position_median_err_m_pnp": float(np.median(pe))}

# --- 6. tracking -------------------------------------------------------------------------
c = make_calib(cam, 8, 0.0)
trk = MapTracker(); hd, sp = [], []
for i in range(80):
    t = i / 5.0
    xy = np.array([-8, 25]) + 1.3 * t * np.array([math.sin(math.radians(60)), math.cos(math.radians(60))])
    m = measure(c, person_bbox(cam, xy, 0.0))
    tr = trk.step(t, [(m["E"], m["N"], m["cov"])])
    if i > 15 and tr:
        hd.append(((tr[0].heading_deg - 60 + 180) % 360) - 180); sp.append(tr[0].speed - 1.3)
summary["tracking_5fps_1.3mps"] = {"heading_median_abs_err_deg": float(np.median(np.abs(hd))),
                                   "speed_median_abs_err_mps": float(np.median(np.abs(sp))),
                                   "note": "single calibration, so includes a fixed calibration bias"}

json.dump(summary, open(f"{OUT}/sim_summary.json", "w"), indent=1)
for k in ["methods_cam1.5m_k6"]:
    for m, D in summary[k].items(): print(k, m, {d: round(v[0],2) if isinstance(v,list) else round(v,2) for d, v in D.items()})
for k in ["pnp_by_height_k6","error_vs_k_at_30m","terrain_bumps_pnp_k8","pose","tracking_5fps_1.3mps"]: print(k, json.dumps(summary[k]))
