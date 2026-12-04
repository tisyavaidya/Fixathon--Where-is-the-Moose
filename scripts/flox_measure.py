"""Measure every Flox detection for one camera: fisheye camera -> map position, distance,
height, uncertainty, tracks with heading and speed, plus consistency checks.

    python scripts/flox_measure.py --data data/flox_challenge_a_pixel_to_gps --camera EDGE-001-000068 \
        --landmarks calib/EDGE-001-000068_landmarks.csv --lens calib/lens.json --out results/EDGE-001-000068
    (or --calib calib/<cam>.json from click_calib.py --fisheye --ortho data/ortho_<cam>)

Contract: pixels in the 1920x1080 frame, foot point = bottom-centre of the box,
time = frame_index / 2 s, ground = metres east/north of the camera in SWEREF 99 TM
(EPSG:3006), rows keyed by event_id + frame_index.

Outputs: calib_fitted.json, animals.csv, tracks.csv, accuracy.csv, summary.json, camera.json
"""
import argparse, csv, json, math, os, sys
from collections import defaultdict
from datetime import datetime, timedelta
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam import GroundCalib
from geocam.fisheye import FisheyeCalib
from geocam.flox import read_landmarks_csv
from geocam.measure import position_cov, height_from_pose
from geocam.geo import crs_to_wgs84, wgs84_to_crs
from geocam.track import MapTracker

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--camera", required=True)
ap.add_argument("--landmarks", help="calib/<camera>_landmarks.csv with u, v, lat, lon")
ap.add_argument("--calib", help="alternative: click_calib.py --fisheye output (needs --ortho for its CRS)")
ap.add_argument("--ortho", help="prefix of an ortho with .crs.json (only to read the CRS)")
ap.add_argument("--lens", help="calib/lens.json from lens_fit.py (shared lens); omitted = fit lens per camera")
ap.add_argument("--lens_soft", action="store_true", help="let landmarks adjust the lens focal length a little (10%)")
ap.add_argument("--min_score", type=float, default=0.5); ap.add_argument("--max_sigma", type=float, default=3.0)
ap.add_argument("--gate_m", type=float, default=3.0, help="max move per 0.5 s when linking boxes into tracks")
ap.add_argument("--foot_px_sigma", type=float, default=3.0); ap.add_argument("--out", default="results")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

cams = {c["device_serial"]: c for c in json.load(open(os.path.join(a.data, "cameras.json")))}
cam = cams[a.camera]
events = [json.loads(l) for l in open(os.path.join(a.data, "events.jsonl")) if l.strip()]
events = sorted([e for e in events if e["device_serial"] == a.camera], key=lambda e: e["event_time_utc"])
crs = json.load(open(a.ortho + ".crs.json"))["crs"] if a.ortho else "EPSG:3006"
camE, camN = wgs84_to_crs(cam["camera_lat"], cam["camera_lon"], crs)
if a.landmarks:
    px, EN = read_landmarks_csv(a.landmarks, crs)
else:
    px, EN = GroundCalib.from_json(a.calib).pairs
v0 = cv2.VideoCapture(os.path.join(a.data, events[0]["video"]))
W, H = int(v0.get(3)), int(v0.get(4))
lens = json.load(open(a.lens)) if a.lens else None
if lens and a.lens_soft:
    lens["soft"] = True
calib = FisheyeCalib.fit(px, EN, (W, H), (camE, camN), cam["camera_heading_deg"], crs=crs, lens=lens)
calib.to_json(os.path.join(a.out, "calib_fitted.json"))
print(f"{a.camera}: {len(px)} landmarks, rms {calib.info['rms_px']:.1f} px, height {calib.height:.2f} m, "
      f"tilt {calib.pitch_deg:.1f} deg, heading {calib.yaw_deg % 360:.1f} (record {cam['camera_heading_deg']}), "
      f"GPS shift {math.hypot(calib.dE, calib.dN):.1f} m, f {calib.f:.0f} px{' (lens fixed)' if lens and not a.lens_soft else ''}")

BANDS = [(0, 10), (10, 25), (25, 50), (50, 1e9)]


def band(d):
    for lo, hi in BANDS:
        if lo <= d < hi:
            return f"{lo}-{hi} m" if hi < 1e9 else f">{lo} m"


def med_by_band(pairs):
    out = defaultdict(list)
    for d, v in pairs:
        if v is not None and np.isfinite(v):
            out[band(d)].append(v)
    return {k: [round(float(np.median(v)), 2), len(v)] for k, v in sorted(out.items())}


C0 = calib.camera_position
# ------------------------------------------------------------------ check 3: leave-one-out
acc = []
if len(px) >= 5:
    for i, e in enumerate(calib.loo_errors()):
        d = float(math.hypot(*(EN[i] - C0[:2])))
        acc.append(dict(method="fisheye", test="leave_one_out", landmark=i, landmark_dist_m=round(d, 2),
                        band=band(d), error_m=round(e, 3)))
with open(os.path.join(a.out, "accuracy.csv"), "w", newline="") as f:
    if acc:
        w = csv.DictWriter(f, fieldnames=list(acc[0])); w.writeheader(); w.writerows(acc)

# ------------------------------------------------------------------ valid image area (inside the lens circle)
stack = []
for e in events[:4]:
    cap = cv2.VideoCapture(os.path.join(a.data, e["video"]))
    for fi in (5, 30, 55):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, fr = cap.read()
        if ok:
            stack.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
inside = cv2.erode((np.median(np.stack(stack), 0) > 30).astype(np.uint8), np.ones((25, 25), np.uint8)) if stack else None

HEADUP = {"Roe deer": 1.0, "Deer": 1.0, "Fallow deer": 1.15, "Red deer": 1.75, "Moose": 2.3, "Wild boar": 0.95,
          "Fox": 0.5, "Red fox": 0.5, "Hares": 0.35, "Badger": 0.3}


def is_night(ev):
    cap = cv2.VideoCapture(os.path.join(a.data, ev["video"])); cap.set(cv2.CAP_PROP_POS_FRAMES, 10)
    ok, fr = cap.read()
    return bool(ok and cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)[..., 1].mean() < 12)


rows, track_rows, dropped = [], [], defaultdict(int)
for ev in events:
    det = json.load(open(os.path.join(a.data, ev["detections"])))
    t0 = datetime.fromisoformat(ev["event_time_utc"])
    species = (ev.get("taxa_names_en") or ["animal"])[0]
    label = "deer" if any("deer" in s.lower() or s in ("Wapiti", "Cattle") for s in ev.get("taxa_names_en", [])) else species.lower()
    night = is_night(ev)
    boxes = []
    for fr in det["frames"]:
        if fr["score"] < a.min_score:
            dropped["low_score"] += 1; continue
        x, y, w, h = fr["bbox"]
        b = (x * W, y * H, (x + w) * W, (y + h) * H)
        uv = np.array([(b[0] + b[2]) / 2, b[3]])
        if inside is not None and not inside[min(int(uv[1]), H - 1), min(int(uv[0]), W - 1)]:
            dropped["outside_lens_circle"] += 1; continue
        boxes.append((fr, b, uv))
    if night:                                   # lens glare: small boxes that never move
        cells = defaultdict(int)
        for fr, b, uv in boxes:
            cells[(round(uv[0] / 15), round(uv[1] / 15))] += 1
        keep = []
        for fr, b, uv in boxes:
            if cells[(round(uv[0] / 15), round(uv[1] / 15))] >= 10 and (b[3] - b[1]) < 60:
                dropped["static_night_glare"] += 1
            else:
                keep.append((fr, b, uv))
        boxes = keep
    by_frame = defaultdict(list)
    for item in boxes:
        by_frame[item[0]["frame_index"]].append(item)
    trk = MapTracker(gate_m=a.gate_m, max_misses=4, q=0.8)
    for fi in sorted(by_frame):
        t = fi / 2.0
        frame_rows, dets = [], []
        for fr, b, uv in by_frame[fi]:
            top = np.array([(b[0] + b[2]) / 2, b[1]])
            if not calib.is_below_horizon(uv)[0]:
                dropped["above_horizon"] += 1; continue
            E, N = calib.img_to_map(uv)[0]
            cov = position_cov(calib, uv, (a.foot_px_sigma, a.foot_px_sigma))
            sig = float(math.sqrt(max(np.linalg.eigvalsh(cov)))) if np.all(np.isfinite(cov)) else float("inf")
            hgt = height_from_pose(calib, b, foot_uv=uv, top_uv=top)
            Cc, d_foot = calib.pixel_ray(uv); _, d_top = calib.pixel_ray(top)
            slant = float(np.linalg.norm(np.array([E - calib.origin[0], N - calib.origin[1], 0]) - Cc))
            alpha = math.acos(float(np.clip(d_foot @ d_top, -1, 1)))          # angular height of the box
            Hs = HEADUP.get(species, 1.0)
            slant_size = Hs / (2 * math.tan(alpha / 2)) if alpha > 1e-4 else float("nan")   # check 2: size vs distance
            lat, lon = crs_to_wgs84(E, N, crs)
            d = float(math.hypot(E - C0[0], N - C0[1]))
            r = dict(event_id=ev["event_id"], frame_index=fi, image_id=f"{ev['event_id'][:8]}_f{fi:02d}",
                     video=ev["video"], timestamp=(t0 + timedelta(seconds=t)).isoformat(), burst_id=ev["event_id"],
                     species=label, conf=fr["score"], x1=round(b[0], 1), y1=round(b[1], 1), x2=round(b[2], 1), y2=round(b[3], 1),
                     foot_u=round(uv[0], 1), foot_v=round(uv[1], 1), east_m=round(E - C0[0], 2), north_m=round(N - C0[1], 2),
                     E=round(E, 2), N=round(N, 2), lat=round(float(lat), 7), lon=round(float(lon), 7), dist_m=round(d, 2),
                     slant_from_feet_m=round(slant, 2), slant_from_size_m=round(slant_size, 2),
                     size_ratio=round(slant_size / slant, 2) if slant > 0 and np.isfinite(slant_size) else "",
                     height_m=round(hgt, 2), sigma_m=round(sig, 2), size_check="", valid=True,
                     reliable=sig <= a.max_sigma, dist_band=band(d), night=night,
                     track_id="", heading_deg="", speed_mps="")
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
                track_rows.append(dict(event_id=ev["event_id"], track_id=r["track_id"], frame_index=fi,
                                       foot_u=r["foot_u"], foot_v=r["foot_v"], score=r["conf"],
                                       east_m=r["east_m"], north_m=r["north_m"], speed_mps=r["speed_mps"],
                                       heading_deg=r["heading_deg"]))
        rows.extend(frame_rows)

# drop short tracks (< 3 frames) from the track table
n_by_track = defaultdict(int)
for t in track_rows:
    n_by_track[t["track_id"]] += 1
track_rows = [t for t in track_rows if n_by_track[t["track_id"]] >= 3]
for name, data in (("animals.csv", rows), ("tracks.csv", track_rows)):
    with open(os.path.join(a.out, name), "w", newline="") as f:
        if data:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

# ------------------------------------------------------------------ check 4: plausible motion
per_track = defaultdict(list)
for t in track_rows:
    if t["speed_mps"] != "":
        per_track[t["track_id"]].append(float(t["speed_mps"]))
track_speed = {k: float(np.median(v)) for k, v in per_track.items() if v}
rel = [r for r in rows if r["reliable"]]
summ = dict(camera=a.camera, model="fisheye", n_landmarks=len(px), lens=lens and {k: lens[k] for k in ("f", "k1") if k in lens},
            loo_median_m={"fisheye": float(np.median([r["error_m"] for r in acc])) if acc else None},
            loo_by_band_median_n={"fisheye": med_by_band([(r["landmark_dist_m"], r["error_m"]) for r in acc])},
            fitted_camera=calib.info, n_boxes=len(rows), n_reliable=len(rel), dropped=dict(dropped),
            animals_by_band={b_: sum(r["dist_band"] == b_ for r in rel) for b_ in sorted({r["dist_band"] for r in rel})},
            size_vs_distance_ratio_by_band=med_by_band([(r["dist_m"], r["size_ratio"] if r["size_ratio"] != "" else None) for r in rel]),
            motion=dict(n_tracks=len(track_speed),
                        median_speed_mps=round(float(np.median(list(track_speed.values()))), 2) if track_speed else None,
                        share_tracks_0_to_2_5_mps=round(float(np.mean([0 <= s <= 2.5 for s in track_speed.values()])), 2) if track_speed else None),
            size_check_counts={}, two_landmark_median_m=None,
            notes="size_ratio = distance from box height (head-up height prior) / distance from feet; 1.0 = consistent")
json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
json.dump(dict(type="flox", camera=a.camera, data=os.path.abspath(a.data), lat=cam["camera_lat"], lon=cam["camera_lon"],
               heading_record=cam["camera_heading_deg"], crs=crs, camE=camE, camN=camN, height=round(calib.height, 2),
               img_size=[W, H]), open(os.path.join(a.out, "camera.json"), "w"), indent=1)
print(json.dumps({k: summ[k] for k in ("loo_by_band_median_n", "n_boxes", "n_reliable", "dropped", "animals_by_band",
                                       "size_vs_distance_ratio_by_band", "motion")}, indent=1))
