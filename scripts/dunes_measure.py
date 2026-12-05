"""Measure every animal for one camera of a Camtrap DP package (Amsterdam dunes pilots).

    python scripts/dunes_measure.py --package data/pilot2 --deployment <deploymentID> \
        --calib calib/<cam>.json --ortho data/ortho_cam1 --boxes expert   # or --boxes md --md_json data/detections.json
        [--hfov 52] [--height 0.30] [--model known|pnp|homography] --out results/<cam>

Inputs
  calib/<cam>.json  from click_calib.py (camera pixels <-> ortho map coordinates)
  data/ortho_cam1.* from fetch_pdok.py (png, pgw, crs.json)
Outputs (shared contract: image_id = mediaID, pixels in original size,
         ground = metres east/north of the FITTED camera in UTM 31N)
  animals.csv     one row per animal box: position, distance, height, uncertainty, size check, burst heading/speed
  accuracy.csv    leave-one-out landmark error per method, and 2-landmark calibration error
  summary.json    headline numbers for the video
"""
import argparse, csv, itertools, json, math, os, sys
from collections import defaultdict
from datetime import datetime
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam import GroundCalib, K_from_fov
from geocam.measure import foot_point, height_from_pose, position_cov
from geocam.geo import crs_to_wgs84, wgs84_to_crs
from geocam.camtrap import CamtrapPackage, load_megadetector, ANIMAL_HEIGHT_M

ap = argparse.ArgumentParser()
ap.add_argument("--package", required=True); ap.add_argument("--deployment", required=True)
ap.add_argument("--calib", required=True); ap.add_argument("--ortho", required=True, help="prefix of fetch_pdok output")
ap.add_argument("--boxes", choices=["expert", "md"], default="expert"); ap.add_argument("--md_json")
ap.add_argument("--md_conf", type=float, default=0.5)
ap.add_argument("--hfov", type=float); ap.add_argument("--height", type=float)
ap.add_argument("--model", choices=["known", "pnp", "homography"], default=None)
ap.add_argument("--foot_px_sigma", type=float, default=3.0)
ap.add_argument("--k1", type=float, default=0.0, help="radial lens distortion (100 deg wide lens: tune with scripts/tune_k1.py; 0 = none)")
ap.add_argument("--center_frac", type=float, default=1.0,
                help="keep only boxes whose foot point lies within this fraction of the half-diagonal from the image centre")
ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

pkg = CamtrapPackage(a.package)
info = pkg.deployment_info(a.deployment)
meta = json.load(open(a.ortho + ".crs.json"))
crs = meta["crs"]
hfov = a.hfov or info["lens_deg"]
height = a.height or info["height_m"]
if not hfov:
    sys.exit("no lens angle in deployment tags - pass --hfov (Snyper regular lens: 52)")
media = pkg.media_for(a.deployment)
first = next(p for p in (pkg.image_path(m["mediaID"]) for m in media) if p)
H_, W_ = cv2.imread(first).shape[:2]
K = K_from_fov(W_, H_, hfov)
camE, camN = wgs84_to_crs(info["lat"], info["lon"], crs)                 # camera in ortho CRS
D = np.array([a.k1, 0, 0, 0], float)


def undist(pts):
    pts = np.atleast_2d(np.asarray(pts, float))
    if not a.k1:
        return pts
    return cv2.undistortPoints(pts.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)


cam_px_raw, map_xy = GroundCalib.from_json(a.calib).pairs
cam_px = undist(cam_px_raw)
n = len(cam_px)
far = [float(math.hypot(*(m - (camE, camN)))) for m in map_xy]
if sum(d > 15 for d in far):
    print(f"note: {sum(d > 15 for d in far)} of {n} landmarks are beyond 15 m - at 30-50 cm camera height "
          f"they sit in a few pixel rows; prefer near landmarks")
print(f"camera {a.deployment}: {W_}x{H_}, hfov {hfov} deg, height {height} m, {n} landmarks, CRS {crs}")


def fit(method, idx):
    if method in ("known", "known_fixedpos"):
        return GroundCalib.fit_known_camera(cam_px[idx], map_xy[idx], K, (camE, camN), height,
                                            img_size=(W_, H_), yaw0_deg=info["heading_deg"],
                                            free_position=(method == "known"))
    if method == "pnp":
        return GroundCalib.fit_pnp(cam_px[idx], map_xy[idx], K, img_size=(W_, H_))
    return GroundCalib.fit(cam_px[idx], map_xy[idx], img_size=(W_, H_)).set_intrinsics(K)


model = a.model or ("known" if height else "pnp")
calib = fit(model, np.arange(n))
fitE, fitN = calib.camera_position[:2]               # fitted camera (the deployment GPS can be metres off)
camU = np.array(wgs84_to_crs(*crs_to_wgs84(fitE, fitN, crs), "EPSG:32631"))     # ... in UTM 31N
print(f"fitted camera is {math.hypot(fitE - camE, fitN - camN):.2f} m from the deployment record")


def cam_dist(xy):
    return float(math.hypot(xy[0] - fitE, xy[1] - fitN))


# ------------------------------------------------------------ accuracy
acc = []
minpts = {"known": 2, "known_fixedpos": 2, "pnp": 5, "homography": 5}
for method in ["known", "known_fixedpos", "pnp", "homography"]:
    if method.startswith("known") and not height:
        continue
    if n - 1 < minpts[method]:
        continue
    for i in range(n):
        idx = np.array([j for j in range(n) if j != i])
        try:
            c = fit(method, idx)
            e = float(np.linalg.norm(c.img_to_map(cam_px[i])[0] - map_xy[i]))
        except Exception:
            e = float("nan")
        acc.append(dict(method=method, test="leave_one_out", n_calib=n - 1, landmark=i,
                        landmark_dist_m=cam_dist(map_xy[i]), error_m=e))
for meth in (["known", "known_fixedpos"] if height and n >= 3 else []):   # "limited manual calibration"
    for pair in itertools.combinations(range(n), 2):
        try:
            c = fit(meth, np.array(pair))
        except Exception:
            c = None
        for i in sorted(set(range(n)) - set(pair)):
            e = float(np.linalg.norm(c.img_to_map(cam_px[i])[0] - map_xy[i])) if c is not None else float("nan")
            acc.append(dict(method=meth, test="two_landmarks", n_calib=2, landmark=i,
                            landmark_dist_m=cam_dist(map_xy[i]), error_m=e))
with open(os.path.join(a.out, "accuracy.csv"), "w", newline="") as f:      # header even when too few landmarks
    w = csv.DictWriter(f, fieldnames=["method", "test", "n_calib", "landmark", "landmark_dist_m", "error_m"])
    w.writeheader(); w.writerows(acc)


BANDS = [(0, 5), (5, 10), (10, 15), (15, 1e9)]


def band(d):
    for lo, hi in BANDS:
        if lo <= d < hi:
            return f"{lo}-{hi} m" if hi < 1e9 else f">{lo} m"


def by_band(method, test):
    out = {}
    for r in acc:
        if r["method"] == method and r["test"] == test and not math.isnan(r["error_m"]):
            out.setdefault(band(r["landmark_dist_m"]), []).append(r["error_m"])
    return {k: [round(float(np.median(v)), 2), len(v)] for k, v in sorted(out.items())}


def med(method, test):
    v = [r["error_m"] for r in acc if r["method"] == method and r["test"] == test and not math.isnan(r["error_m"])]
    return (float(np.median(v)), len(v)) if v else (None, 0)


summ = dict(deployment=a.deployment, model=model, hfov_deg=hfov, camera_height_m=height, n_landmarks=n,
            loo_median_m={m: med(m, "leave_one_out")[0] for m in ["known", "known_fixedpos", "pnp", "homography"]},
            loo_by_band_median_n={m: by_band(m, "leave_one_out") for m in ["known", "pnp", "homography"]},
            two_landmark_median_m=med("known", "two_landmarks")[0],
            two_landmark_fixedpos_median_m=med("known_fixedpos", "two_landmarks")[0],
            two_landmark_by_band_median_n=by_band("known", "two_landmarks"),
            lens_k1=a.k1,
            fit_info=getattr(calib, "fit_info", None))
if n >= 5:
    pc = fit("pnp", np.arange(n))
    off = float(math.hypot(pc.camera_position[0] - camE, pc.camera_position[1] - camN))
    summ["pnp_camera_vs_deployment_record"] = dict(offset_m=round(off, 2), est_height_m=round(float(pc.camera_position[2]), 2),
                                                    record_uncertainty_m=info["uncertainty_m"])
calib.to_json(os.path.join(a.out, "calib_fitted.json"))

# ------------------------------------------------------------ animals
if a.boxes == "expert":
    boxes = pkg.expert_boxes(W_, H_)
    boxes = {k: [(b[0], b[1], b[2], b[3], b[4], 1.0) for b in v] for k, v in boxes.items()}
    if not any(m["mediaID"] in boxes for m in media):
        sys.exit("this package has no expert bounding boxes for this camera - run MegaDetector and use --boxes md")
else:
    boxes = load_megadetector(a.md_json, pkg, a.md_conf, deployment=a.deployment)
species_of = pkg.species_by_event()
event_of = pkg.event_of_media()
rows = []
for m in media:
    mid = m["mediaID"]
    for (x1, y1, x2, y2, sp, conf) in boxes.get(mid, []):
        if sp in ("animal", "", None):
            sp = species_of.get(mid) or species_of.get(event_of.get(mid, ""), "animal")   # photo label beats burst label
        if sp == "Homo sapiens":
            continue
        b = (x1, y1, x2, y2)
        uv_raw = foot_point(b)
        if a.center_frac < 1.0 and math.hypot(uv_raw[0] - W_ / 2, uv_raw[1] - H_ / 2) > a.center_frac * math.hypot(W_ / 2, H_ / 2):
            continue
        uv = undist(uv_raw)[0]
        top = undist([(x1 + x2) / 2, y1])[0]
        valid = bool(calib.is_below_horizon(uv)[0])
        E, N = calib.img_to_map(uv)[0]
        lat, lon = crs_to_wgs84(E, N, crs)
        U = np.array(wgs84_to_crs(lat, lon, "EPSG:32631"))
        cov = position_cov(calib, uv, (a.foot_px_sigma, a.foot_px_sigma))
        sig = float(math.sqrt(max(np.linalg.eigvalsh(cov))))
        h = height_from_pose(calib, b, foot_uv=uv, top_uv=top)
        lo_hi = ANIMAL_HEIGHT_M.get(sp)
        chk = "" if not lo_hi or not math.isfinite(h) else ("ok" if lo_hi[0] * 0.8 <= h <= lo_hi[1] * 1.2 else ("too_small" if h < lo_hi[0] else "too_large"))
        rows.append(dict(image_id=mid, deployment=a.deployment, file=m.get("fileName", ""), timestamp=m.get("timestamp", ""),
                         burst_id=event_of.get(mid, ""), species=sp, conf=round(conf, 3),
                         x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1),
                         foot_u=round(uv_raw[0], 1), foot_v=round(uv_raw[1], 1),
                         east_m=round(U[0] - camU[0], 2), north_m=round(U[1] - camU[1], 2),
                         lat=round(float(lat), 7), lon=round(float(lon), 7),
                         dist_m=round(float(math.hypot(*(U - camU))), 2), height_m=round(h, 2),
                         sigma_m=round(sig, 2), size_check=chk, valid=valid,
                         reliable=valid and sig < 2.0, dist_band=band(float(math.hypot(*(U - camU)))),
                         heading_deg="", speed_mps=""))

# burst heading/speed: largest box per image, first -> last valid frame in the burst


def ts(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


by_burst = defaultdict(dict)
for r in rows:
    if r["burst_id"] and r["reliable"]:
        area = (r["x2"] - r["x1"]) * (r["y2"] - r["y1"])
        cur = by_burst[r["burst_id"]].get(r["image_id"])
        if cur is None or area > (cur["x2"] - cur["x1"]) * (cur["y2"] - cur["y1"]):
            by_burst[r["burst_id"]][r["image_id"]] = r
for bid, d in by_burst.items():
    seq = sorted((r for r in d.values() if ts(r["timestamp"]) is not None), key=lambda r: ts(r["timestamp"]))
    if len(seq) >= 2 and ts(seq[-1]["timestamp"]) > ts(seq[0]["timestamp"]):
        de, dn = seq[-1]["east_m"] - seq[0]["east_m"], seq[-1]["north_m"] - seq[0]["north_m"]
        dt = ts(seq[-1]["timestamp"]) - ts(seq[0]["timestamp"])
        for r in rows:
            if r["burst_id"] == bid:
                r["heading_deg"] = round(math.degrees(math.atan2(de, dn)) % 360, 0)
                r["speed_mps"] = round(math.hypot(de, dn) / dt, 2)

with open(os.path.join(a.out, "animals.csv"), "w", newline="") as f:
    if rows:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
rel = [r for r in rows if r["reliable"]]
summ.update(n_animal_boxes=len(rows), n_reliable=len(rel),
            median_dist_m=float(np.median([r["dist_m"] for r in rel])) if rel else None,
            animals_by_band={b_: sum(r["dist_band"] == b_ for r in rel) for b_ in sorted({r["dist_band"] for r in rel})},
            size_check_counts={k: sum(r["size_check"] == k for r in rows) for k in ("ok", "too_small", "too_large")},
            ortho_credit=meta.get("credit"))
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
json.dump(dict(deployment=a.deployment, lat=info["lat"], lon=info["lon"], hfov=hfov, height=height,
               crs=crs, camE=camE, camN=camN, k1=a.k1, ortho=os.path.abspath(a.ortho), package=os.path.abspath(a.package),
               img_size=[W_, H_]), open(os.path.join(a.out, "camera.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
