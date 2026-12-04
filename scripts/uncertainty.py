"""Uncertainty ellipses: rerun pixel_to_latlon ~200 times per foot point with small errors in
pixel, heading, camera height and tilt; the 90% ellipse of the resulting dots is what we
show on the map (small near the camera, large far away).

    python scripts/uncertainty.py --tracks results/tracks.csv --data data/flox_challenge_a_pixel_to_gps \
        --geo geo.py --lens calib/lens.json --out results/uncertainty
      (--geo results / calib also work for fitted FisheyeCalib files)

Works with ANY pixel_to_latlon(camera, u, v): the errors are applied around it -
  pixel    u, v += N(0, sigma_px)                                   (default 3 px)
  tilt     v += f * N(0, sigma_tilt)   (pixels per radian, from lens.json, default 560)
  height   ground offset from the camera scaled by (1 + N(0, sigma_height))   (flat ground: exact)
  heading  ground offset rotated about the camera by N(0, sigma_heading)      (exact)
Outputs: uncertainty.csv (one row per foot point: 90% range along the viewing ray, half-width
across it, share of samples above the horizon, 'far_tail' flag) and ellipses.geojson (the 90%
region as a polygon in lat/lon for the map). Along the ray the spread is heavy-tailed near the
horizon, so the region uses percentiles, not a covariance ellipse.
"""
import argparse, csv, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam.mapper import get_mapper, fitted_camera_position
from geocam.geo import wgs84_to_crs, crs_to_wgs84

ap = argparse.ArgumentParser()
ap.add_argument("--tracks", required=True); ap.add_argument("--data", required=True); ap.add_argument("--geo", required=True)
ap.add_argument("--lens"); ap.add_argument("--f_px", type=float, default=560.0)
ap.add_argument("--n", type=int, default=200); ap.add_argument("--sigma_px", type=float, default=3.0)
ap.add_argument("--sigma_heading_deg", type=float, default=5.0); ap.add_argument("--sigma_height", type=float, default=0.20)
ap.add_argument("--sigma_tilt_deg", type=float, default=2.0); ap.add_argument("--level", type=float, default=0.90)
ap.add_argument("--out", default="results/uncertainty"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
f_px = json.load(open(a.lens))["f"] if a.lens else a.f_px
k2 = -2 * math.log(1 - a.level)                     # chi-square, 2 dof (90% -> 4.605)
mapper = get_mapper(a.geo)
cams = {c["device_serial"]: c for c in json.load(open(os.path.join(a.data, "cameras.json")))}
cam_xy = {}
for cam, c in cams.items():
    fit = fitted_camera_position(a.geo, cam)
    cam_xy[cam] = np.array(fit) if fit is not None else np.array(wgs84_to_crs(c["camera_lat"], c["camera_lon"], "EPSG:3006"))
rng = np.random.default_rng(a.seed)
rows = list(csv.DictReader(open(a.tracks)))
out, feats = [], []
for r in rows:
    cam, u, v = r["camera"], float(r["foot_u"]), float(r["foot_v"])
    C = cam_xy[cam]
    du = rng.normal(0, a.sigma_px, a.n); dv = rng.normal(0, a.sigma_px, a.n) + f_px * np.radians(rng.normal(0, a.sigma_tilt_deg, a.n))
    sh = 1 + rng.normal(0, a.sigma_height, a.n); rot = np.radians(rng.normal(0, a.sigma_heading_deg, a.n))
    P = []
    for i in range(a.n):
        lat, lon = mapper(cam, u + du[i], v + dv[i])
        if not np.isfinite(lat):
            continue
        E, N = wgs84_to_crs(lat, lon, "EPSG:3006")
        d = (np.array([E, N]) - C) * sh[i]
        c_, s_ = math.cos(rot[i]), math.sin(rot[i])
        P.append(C + np.array([c_ * d[0] + s_ * d[1], -s_ * d[0] + c_ * d[1]]))    # clockwise = compass
    lost = 1 - len(P) / a.n
    base = dict(event_id=r["event_id"], camera=cam, track_id=r["track_id"], frame_index=r["frame_index"],
                foot_u=u, foot_v=v, samples_above_horizon=round(lost, 3))
    if len(P) < 20:
        out.append(dict(base, region="unbounded")); continue
    P = np.array(P)
    # robust 90% region in polar coordinates around the camera: along the viewing ray the
    # spread is heavy-tailed (near the horizon a small tilt error moves the dot very far), so
    # use percentiles, not a covariance ellipse
    rel = P - C
    dist = np.hypot(rel[:, 0], rel[:, 1]); brg = np.degrees(np.arctan2(rel[:, 0], rel[:, 1]))
    b0 = np.degrees(np.arctan2(*(np.median(rel, 0))))
    brg = (brg - b0 + 180) % 360 - 180 + b0
    lo_q, hi_q = (1 - a.level) / 2 * 100, (1 + a.level) / 2 * 100
    d_lo, d_med, d_hi = np.percentile(dist, [lo_q, 50, hi_q]); b_lo, b_hi = np.percentile(brg, [lo_q, hi_q])
    semi_major = (d_hi - d_lo) / 2; semi_minor = d_med * math.tan(math.radians((b_hi - b_lo) / 2))
    # region outline: annular sector d_lo..d_hi x b_lo..b_hi
    bs = np.linspace(b_lo, b_hi, 12)
    ring = [C + d * np.array([math.sin(math.radians(x)), math.cos(math.radians(x))]) for d, seq in ((d_lo, bs), (d_hi, bs[::-1])) for x in seq]
    ring.append(ring[0])
    lat_lon = [crs_to_wgs84(x, y, "EPSG:3006") for x, y in ring]
    heavy = d_hi > 3 * d_med
    out.append(dict(base, region="far_tail" if heavy else ("ok" if lost < 0.1 else "partly_above_horizon"),
                    dist_m=round(float(d_med), 1), dist_lo_m=round(float(d_lo), 1), dist_hi_m=round(float(d_hi), 1),
                    semi_major_m=round(float(semi_major), 2), semi_minor_m=round(float(semi_minor), 2),
                    bearing_deg=round(float(np.median(brg)) % 360), bearing_spread_deg=round(float(b_hi - b_lo), 1)))
    feats.append(dict(type="Feature", properties={k: out[-1][k] for k in ("event_id", "track_id", "frame_index", "dist_m",
                                                                         "dist_lo_m", "dist_hi_m", "region")},
                      geometry=dict(type="Polygon", coordinates=[[[float(lo), float(la)] for la, lo in lat_lon]])))
keys = sorted({k for o in out for k in o}, key=lambda k: list(out[0].keys()).index(k) if k in out[0] else 99)
with open(os.path.join(a.out, "uncertainty.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out)
json.dump(dict(type="FeatureCollection", features=feats), open(os.path.join(a.out, "ellipses.geojson"), "w"))
ok = [o for o in out if "semi_major_m" in o]
bands = [(0, 10), (10, 25), (25, 50), (50, 1e9)]
summ = {}
for lo, hi in bands:
    sel = [o for o in ok if lo <= o["dist_m"] < hi]
    if sel:
        summ[f"{lo}-{hi if hi < 1e9 else 'inf'} m"] = dict(
            n=len(sel), median_along_ray_half_m=round(float(np.median([o["semi_major_m"] for o in sel])), 2),
            median_across_half_m=round(float(np.median([o["semi_minor_m"] for o in sel])), 2),
            share_far_tail=round(float(np.mean([o["region"] == "far_tail" for o in sel])), 2))
summ["unbounded_or_lost"] = len(out) - len(ok)
summ["settings"] = dict(n=a.n, sigma_px=a.sigma_px, sigma_heading_deg=a.sigma_heading_deg, sigma_height=a.sigma_height,
                        sigma_tilt_deg=a.sigma_tilt_deg, f_px=f_px, level=a.level)
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
