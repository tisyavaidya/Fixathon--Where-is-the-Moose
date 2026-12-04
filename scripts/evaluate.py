"""Evaluate against ground truth (real validation walk).

validation CSV, one row per test stop (team member standing still at a point):
    id, x1, y1, x2, y2, true_lat, true_lon      (bbox from the detector at that moment)
  or id, x1, y1, x2, y2, true_E, true_N        (truth clicked on the orthophoto / surveyed)
optional: truth_source  (e.g. "ortho" or "gps") - reported separately, because phone GPS
          itself has several metres of error and sets a noise floor.

    python scripts/evaluate.py --calib calib.json --val val.csv --hfov 66 \
        --cam_heading 35 --prior_h 1.75 --out results/

Outputs: per-point errors, error vs distance (ours vs bbox-height baseline),
error vs number of calibration landmarks (random subsets of the clicked pairs).
"""
import argparse, csv, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from geocam import GroundCalib, K_from_fov, measure, baseline_bbox_height
from geocam.geo import wgs84_to_tm

ap = argparse.ArgumentParser()
ap.add_argument("--calib", required=True); ap.add_argument("--val", required=True)
ap.add_argument("--hfov", type=float, default=None)
ap.add_argument("--true_cam", default=None, help="json with E,N,height,heading_deg,hfov_deg (e.g. from wt_prepare/wt_align)")
ap.add_argument("--cam_heading", type=float, default=None, help="compass heading of camera axis (deg) for baseline")
ap.add_argument("--cam_lat", type=float, default=None); ap.add_argument("--cam_lon", type=float, default=None)
ap.add_argument("--prior_h", type=float, default=1.75, help="assumed object height for baseline (m)")
ap.add_argument("--out", default="results"); ap.add_argument("--trials", type=int, default=200)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
TC = json.load(open(a.true_cam)) if a.true_cam else None
if TC:
    a.hfov = a.hfov or TC["hfov_deg"]
    a.cam_heading = a.cam_heading if a.cam_heading is not None else TC["heading_deg"]
assert a.hfov, "need --hfov or --true_cam"

c0 = GroundCalib.from_json(a.calib)
w, h = c0.img_size
K = K_from_fov(w, h, a.hfov)
cam_px, map_xy = c0.pairs
calib = GroundCalib.fit_pnp(cam_px, map_xy, K, img_size=(w, h))
homog = GroundCalib.fit(cam_px, map_xy, img_size=(w, h))

rows = list(csv.DictReader(open(a.val)))
B = np.array([[float(r[k]) for k in ("x1", "y1", "x2", "y2")] for r in rows])
if "true_E" in rows[0]:
    T = np.array([[float(r["true_E"]), float(r["true_N"])] for r in rows])
else:
    E, N = wgs84_to_tm([float(r["true_lat"]) for r in rows], [float(r["true_lon"]) for r in rows])
    T = np.c_[E, N]
src = [r.get("truth_source", "unknown") for r in rows]

if TC:
    camE, camN = TC["E"], TC["N"]
elif a.cam_lat is not None:
    camE, camN = wgs84_to_tm(a.cam_lat, a.cam_lon)
else:
    camE, camN = calib.camera_position[:2]
    print("baseline uses PnP-estimated camera position (pass --cam_lat/--cam_lon to use GPS)")

res = []
for b, t, s in zip(B, T, src):
    m = measure(calib, b)
    mh = homog.img_to_map([(b[0] + b[2]) / 2, b[3]])[0]
    d_true = math.hypot(t[0] - camE, t[1] - camN)
    r = dict(dist_true=d_true, err_pnp=math.hypot(m["E"] - t[0], m["N"] - t[1]),
             err_homog=math.hypot(mh[0] - t[0], mh[1] - t[1]), sigma_pred=m["sigma_m"],
             height_m=m["height_m"], truth_source=s)
    if a.cam_heading is not None:
        bE, bN, _ = baseline_bbox_height(b, K[0, 0], camE, camN, a.cam_heading, w / 2, a.prior_h)
        r["err_baseline"] = math.hypot(bE - t[0], bN - t[1])
    res.append(r)

with open(os.path.join(a.out, "eval_points.csv"), "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(res[0].keys())); wr.writeheader(); wr.writerows(res)

# error vs number of calibration landmarks (random subsets)
n = len(cam_px)
rng = np.random.default_rng(0)
kcurve = {}
for k in range(4, n + 1):
    errs = []
    for _ in range((a.trials if len(B) < 500 else 40) if k < n else 1):
        idx = rng.choice(n, k, replace=False)
        try:
            c = GroundCalib.fit_pnp(cam_px[idx], map_xy[idx], K, img_size=(w, h))
        except Exception:
            continue
        P = c.img_to_map(np.c_[(B[:, 0] + B[:, 2]) / 2, B[:, 3]])
        errs.append(np.median(np.linalg.norm(P - T, axis=1)))
    kcurve[k] = [float(np.median(errs)), float(np.percentile(errs, 90))]

# (k-curve capped for speed on big validation sets)
summ = {"n_points": len(res), "n_landmarks": n,
        "median_err_pnp_m": float(np.median([r["err_pnp"] for r in res])),
        "median_err_homography_m": float(np.median([r["err_homog"] for r in res])),
        "error_vs_k_landmarks": kcurve,
        "camera_position_from_pnp": calib.camera_position.tolist(),
        "landmark_loo_err_m": calib.loo_errors().tolist()}
if TC:
    summ["camera_position_err_m"] = float(np.linalg.norm(calib.camera_position[:2] - [TC["E"], TC["N"]]))
    summ["camera_height_est_vs_true_m"] = [float(calib.camera_position[2]), TC["height"]]
dd = np.array([r["dist_true"] for r in res]); ee = np.array([r["err_pnp"] for r in res])
summ["err_pnp_by_distance_median_n"] = {f"{lo}-{hi} m": [float(np.median(ee[(dd >= lo) & (dd < hi)])), int(((dd >= lo) & (dd < hi)).sum())]
    for lo, hi in [(0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 50), (50, 100)] if ((dd >= lo) & (dd < hi)).any()}
if a.cam_heading is not None:
    summ["median_err_baseline_m"] = float(np.median([r["err_baseline"] for r in res]))
for s in set(src):
    summ[f"median_err_pnp_m[{s}]"] = float(np.median([r["err_pnp"] for r in res if r["truth_source"] == s]))
json.dump(summ, open(os.path.join(a.out, "eval_summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
d = np.array([r["dist_true"] for r in res])
ax[0].scatter(d, [r["err_pnp"] for r in res], s=10 if len(res) > 200 else 36, alpha=.5 if len(res) > 200 else 1, color="#257de0", label="Ours (PnP + orthophoto)")
if a.cam_heading is not None:
    ax[0].scatter(d, [r["err_baseline"] for r in res], s=10 if len(res) > 200 else 36, alpha=.5 if len(res) > 200 else 1, marker="s", color="#7a7a7a", label="Baseline: bbox height + compass")
ax[0].set_xlabel("Distance from camera (m)"); ax[0].set_ylabel("Position error (m)")
ax[0].set_ylim(0, min(30, ax[0].get_ylim()[1])); ax[0].set_title("REAL validation: error vs distance", fontsize=10); ax[0].grid(alpha=.25); ax[0].legend(frameon=False, fontsize=8)
ks = sorted(kcurve)
ax[1].plot(ks, [kcurve[k][0] for k in ks], "-o", color="#257de0", lw=2, label="median")
ax[1].plot(ks, [kcurve[k][1] for k in ks], "--o", color="#f47230", lw=2, label="90th percentile")
ax[1].set_xlabel("Calibration landmarks used"); ax[1].set_ylabel("Median position error (m)")
ax[1].set_title("REAL validation: landmarks needed", fontsize=10); ax[1].grid(alpha=.25); ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "eval_plots.png"), dpi=150)
