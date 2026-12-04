"""Clean the Flox edge-model boxes for all cameras -> results/boxes_clean.csv (+ boxes_dropped.csv).

    python scripts/clean_boxes.py --data data/flox_challenge_a_pixel_to_gps --out results

Contract: pixels in the 1920x1080 frame (u = x*1920, v = y*1080), foot point = bottom-centre,
time = frame_index / 2 s, rows keyed by event_id + frame_index.
Drops, with the reason written to boxes_dropped.csv:
  low_score       score under --min_score (0.5)
  outside_circle  foot point in the dark border outside the fisheye image circle
  night_glare     night clip, TINY box (< --glare_max_h px) that sits still (same 15 px cell >= --static_n times)
Still boxes that are not tiny are kept but flagged static=True: at night they are often real deer
standing still (eyeshine visible) - checked by eye on clips d7a09811 and c3cd4edf.
Night = sun more than 6 deg below the horizon at the camera at clip time (IR clips).
"""
import argparse, csv, json, os, sys
from collections import defaultdict
from datetime import datetime, timedelta
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tracking.sun import sun_elevation_deg

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", default="results")
ap.add_argument("--min_score", type=float, default=0.5); ap.add_argument("--static_n", type=int, default=8)
ap.add_argument("--glare_max_h", type=float, default=30,
                help="only boxes smaller than this (px) can be dropped as glare; checked by eye: still deer at night are 40-70 px")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
W, H = 1920, 1080
events = [json.loads(l) for l in open(os.path.join(a.data, "events.jsonl")) if l.strip()]
by_cam = defaultdict(list)
for e in events:
    by_cam[e["device_serial"]].append(e)

# image-circle mask per camera: bright in the median of many frames, eroded a little
masks = {}
for cam, evs in by_cam.items():
    stack = []
    for e in evs:
        cap = cv2.VideoCapture(os.path.join(a.data, e["video"]))
        for fi in (5, 30, 55):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, f = cap.read()
            if ok:
                stack.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    med = np.median(np.stack(stack), 0)
    masks[cam] = cv2.erode((med > 30).astype(np.uint8), np.ones((15, 15), np.uint8))
    cv2.imwrite(os.path.join(a.out, f"circle_mask_{cam}.png"), masks[cam] * 255)

keep, drop, per_clip = [], [], []
for e in sorted(events, key=lambda e: (e["device_serial"], e["event_time_utc"])):
    t0 = datetime.fromisoformat(e["event_time_utc"])
    elev = sun_elevation_deg(e["camera_lat"], e["camera_lon"], t0)
    night = elev < -6
    det = json.load(open(os.path.join(a.data, e["detections"])))
    rows = []
    for fr in det["frames"]:
        x, y, w, h = fr["bbox"]
        x1, y1, x2, y2 = x * W, y * H, (x + w) * W, (y + h) * H
        fu, fv = (x1 + x2) / 2, y2
        rows.append(dict(event_id=e["event_id"], camera=e["device_serial"], frame_index=fr["frame_index"],
                         t_s=fr["frame_index"] / 2, timestamp_utc=(t0 + timedelta(seconds=fr["frame_index"] / 2)).isoformat(),
                         x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1), w_px=round(x2 - x1, 1),
                         h_px=round(y2 - y1, 1), foot_u=round(fu, 1), foot_v=round(fv, 1), score=fr["score"],
                         night=night, sun_elev_deg=round(elev, 1), label="deer", model_class=fr.get("class_name", "")))
    cells = defaultdict(int)
    for r in rows:
        cells[(round(r["foot_u"] / 15), round(r["foot_v"] / 15))] += 1
    reasons = defaultdict(int)
    for r in rows:
        r["static"] = cells[(round(r["foot_u"] / 15), round(r["foot_v"] / 15))] >= a.static_n
        m = masks[r["camera"]]
        why = None
        if r["score"] < a.min_score:
            why = "low_score"
        elif not m[min(int(r["foot_v"]), H - 1), min(int(r["foot_u"]), W - 1)]:
            why = "outside_circle"
        elif night and r["h_px"] < a.glare_max_h and cells[(round(r["foot_u"] / 15), round(r["foot_v"] / 15))] >= a.static_n:
            why = "night_glare"
        if why:
            reasons[why] += 1; drop.append(dict(r, reason=why))
        else:
            keep.append(r)
    per_clip.append(dict(camera=e["device_serial"], event_id=e["event_id"][:8], night=night, sun_elev=round(elev, 1),
                         boxes=len(rows), kept=len(rows) - sum(reasons.values()), **reasons))
for name, data in (("boxes_clean.csv", keep), ("boxes_dropped.csv", drop)):
    with open(os.path.join(a.out, name), "w", newline="") as f:
        if data:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
json.dump(per_clip, open(os.path.join(a.out, "boxes_clean_summary.json"), "w"), indent=1)
for p in per_clip:
    print(p)
print(f"kept {len(keep)} of {len(keep) + len(drop)} boxes -> {a.out}/boxes_clean.csv")
