"""Measure every Flox detection for one camera: fisheye calibration -> map position,
distance, height, uncertainty, tracks with heading and speed.

    python scripts/flox_measure.py --data data/flox_challenge_a_pixel_to_gps --camera EDGE-001-000068 \
        --calib calib/EDGE-001-000068.json --ortho data/ortho_068 --out results/EDGE-001-000068

Inputs
  calib/<cam>.json   clicked landmark pairs from click_calib.py --fisheye (raw fisheye pixels <-> ortho map)
  data/ortho_<cam>.* aerial photo from fetch_esri.py (png, pgw, crs.json; SWEREF 99 TM)
Outputs (same files the app reads)
  animals.csv   one row per box: map position, distance, height, sigma, track id, heading, speed
  accuracy.csv  leave-one-out landmark error by distance band
  summary.json  headline numbers + fitted camera (height, tilt, f, heading vs record, GPS shift)
"""
import argparse, csv, glob, json, math, os, sys
from collections import defaultdict
from datetime import datetime, timedelta
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam import GroundCalib
from geocam.fisheye import FisheyeCalib
from geocam.measure import position_cov, height_from_pose
from geocam.geo import crs_to_wgs84, wgs84_to_crs
from geocam.track import MapTracker

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--camera", required=True, help="device serial, e.g. EDGE-001-000068")
ap.add_argument("--calib", required=True); ap.add_argument("--ortho", required=True)
ap.add_argument("--min_score", type=float, default=0.5); ap.add_argument("--max_sigma", type=float, default=3.0)
ap.add_argument("--foot_px_sigma", type=float, default=3.0); ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

cams = {c["device_serial"]: c for c in json.load(open(os.path.join(a.data, "cameras.json")))}
cam = cams[a.camera]
events = [json.loads(l) for l in open(os.path.join(a.data, "events.jsonl")) if l.strip()]
events = [e for e in events if e["device_serial"] == a.camera]
crs = json.load(open(a.ortho + ".crs.json"))["crs"]
camE, camN = wgs84_to_crs(cam["camera_lat"], cam["camera_lon"], crs)
pairs = GroundCalib.from_json(a.calib).pairs
v0 = cv2.VideoCapture(os.path.join(a.data, events[0]["video"]))
W, H = int(v0.get(3)), int(v0.get(4))
calib = FisheyeCalib.fit(pairs[0], pairs[1], (W, H), (camE, camN), cam["camera_heading_deg"], crs=crs)
calib.to_json(os.path.join(a.out, "calib_fitted.json"))
print(f"{a.camera}: {len(pairs[0])} landmarks, rms {calib.info['rms_px']:.1f} px, height {calib.height:.2f} m, "
      f"pitch {calib.pitch_deg:.1f} deg, heading {calib.yaw_deg % 360:.1f} (record {cam['camera_heading_deg']}), "
      f"GPS shift {math.hypot(calib.dE, calib.dN):.1f} m, f {calib.f:.0f} px")

BANDS = [(0, 10), (10, 20), (20, 40), (40, 1e9)]


def band(d):
    for lo, hi in BANDS:
        if lo <= d < hi:
            return f"{lo}-{hi} m" if hi < 1e9 else f">{lo} m"


C0 = calib.camera_position
acc = []
if len(pairs[0]) >= 5:
    for i, e in enumerate(calib.loo_errors()):
        d = float(math.hypot(*(pairs[1][i] - C0[:2])))
        acc.append(dict(method="fisheye", test="leave_one_out", landmark=i, landmark_dist_m=round(d, 2),
                        band=band(d), error_m=round(e, 3)))
with open(os.path.join(a.out, "accuracy.csv"), "w", newline="") as f:
    if acc:
        w = csv.DictWriter(f, fieldnames=list(acc[0])); w.writeheader(); w.writerows(acc)

HEADUP = {"Roe deer": (0.8, 1.0), "Deer": (0.7, 1.6), "Fallow deer": (1.0, 1.3), "Red deer": (1.5, 2.0),
          "Moose": (2.0, 2.6), "Wild boar": (0.8, 1.1), "Fox": (0.45, 0.6), "Red fox": (0.45, 0.6),
          "Hares": (0.25, 0.45), "Badger": (0.25, 0.4)}
rows = []
for ev in sorted(events, key=lambda e: e["event_time_utc"]):
    det = json.load(open(os.path.join(a.data, ev["detections"])))
    t0 = datetime.fromisoformat(ev["event_time_utc"])
    species = (ev.get("taxa_names_en") or ["animal"])[0]
    trk = MapTracker(gate_m=6.0, max_misses=6, q=0.8)
    by_frame = defaultdict(list)
    for fr in det["frames"]:
        if fr["score"] >= a.min_score:
            by_frame[fr["frame_index"]].append(fr)
    for fi in sorted(by_frame):
        t = fi / 2.0
        frame_rows, dets = [], []
        for fr in by_frame[fi]:
            x, y, w, h = fr["bbox"]
            b = (x * W, y * H, (x + w) * W, (y + h) * H)
            uv = np.array([(b[0] + b[2]) / 2, b[3]]); top = np.array([(b[0] + b[2]) / 2, b[1]])
            valid = bool(calib.is_below_horizon(uv)[0])
            if not valid:
                continue
            E, N = calib.img_to_map(uv)[0]
            cov = position_cov(calib, uv, (a.foot_px_sigma, a.foot_px_sigma))
            sig = float(math.sqrt(max(np.linalg.eigvalsh(cov)))) if np.all(np.isfinite(cov)) else float("inf")
            hgt = height_from_pose(calib, b, foot_uv=uv, top_uv=top)
            lat, lon = crs_to_wgs84(E, N, crs)
            d = float(math.hypot(E - C0[0], N - C0[1]))
            lo_hi = HEADUP.get(species)
            chk = "" if not lo_hi else ("ok" if lo_hi[0] * 0.8 <= hgt <= lo_hi[1] * 1.2 else ("too_small" if hgt < lo_hi[0] else "too_large"))
            r = dict(image_id=f"{ev['event_id'][:8]}_f{fi:02d}", event_id=ev["event_id"], frame_index=fi,
                     video=ev["video"], timestamp=(t0 + timedelta(seconds=t)).isoformat(), burst_id=ev["event_id"],
                     species=species, conf=fr["score"], x1=round(b[0], 1), y1=round(b[1], 1), x2=round(b[2], 1), y2=round(b[3], 1),
                     foot_u=round(uv[0], 1), foot_v=round(uv[1], 1),
                     east_m=round(E - C0[0], 2), north_m=round(N - C0[1], 2), E=round(E, 2), N=round(N, 2),
                     lat=round(float(lat), 7), lon=round(float(lon), 7), dist_m=round(d, 2), height_m=round(hgt, 2),
                     sigma_m=round(sig, 2), size_check=chk, valid=valid, reliable=valid and sig <= a.max_sigma,
                     dist_band=band(d), track_id="", heading_deg="", speed_mps="", night=ev.get("trigger_sensor", ""))
            frame_rows.append(r)
            if r["reliable"]:
                dets.append((E, N, cov))
        tracks = trk.step(t, dets)
        for r in frame_rows:
            if r["reliable"] and tracks:
                tr = min(tracks, key=lambda tr: math.hypot(tr.x[0] - r["E"], tr.x[1] - r["N"]))
                r["track_id"] = f"{ev['event_id'][:8]}_{tr.id}"
                if tr.hits >= 3:
                    r["heading_deg"], r["speed_mps"] = round(tr.heading_deg), round(tr.speed, 2)
        rows.extend(frame_rows)

with open(os.path.join(a.out, "animals.csv"), "w", newline="") as f:
    if rows:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
rel = [r for r in rows if r["reliable"]]
bands = defaultdict(list)
for r in acc:
    bands[r["band"]].append(r["error_m"])
summ = dict(camera=a.camera, model="fisheye", n_landmarks=len(pairs[0]),
            loo_median_m={"fisheye": float(np.median([r["error_m"] for r in acc])) if acc else None},
            loo_by_band_median_n={"fisheye": {k: [round(float(np.median(v)), 2), len(v)] for k, v in sorted(bands.items())}},
            fitted_camera=calib.info, n_boxes=len(rows), n_reliable=len(rel),
            animals_by_band={b_: sum(r["dist_band"] == b_ for r in rel) for b_ in sorted({r["dist_band"] for r in rel})},
            size_check_counts={k: sum(r["size_check"] == k for r in rows) for k in ("ok", "too_small", "too_large")},
            two_landmark_median_m=None)
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
json.dump(dict(type="flox", camera=a.camera, data=os.path.abspath(a.data), lat=cam["camera_lat"], lon=cam["camera_lon"],
               heading_record=cam["camera_heading_deg"], crs=crs, camE=camE, camN=camN, height=round(calib.height, 2),
               ortho=os.path.abspath(a.ortho), img_size=[W, H]), open(os.path.join(a.out, "camera.json"), "w"), indent=1)
print(json.dumps({k: summ[k] for k in ("loo_median_m", "loo_by_band_median_n", "n_boxes", "n_reliable", "animals_by_band", "size_check_counts")}, indent=1))
