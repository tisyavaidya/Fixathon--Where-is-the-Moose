"""Video -> detections -> map positions -> tracks -> CSV + side-by-side demo video.

    # with MegaDetector v6 (pip install PytorchWildlife; GPU recommended)
    python scripts/run_pipeline.py --video clip.mp4 --calib calib.json \
        --ortho ortho.png --world ortho.pgw --out demo.mp4 --detector megadetector

    # or with precomputed detections (CSV: frame,x1,y1,x2,y2,conf[,label])
    python scripts/run_pipeline.py --video clip.mp4 --dets dets.csv ...

Validation runs: MegaDetector's "person" class detects the team member.
"""
import argparse, csv, math, os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam import GroundCalib, measure, MapTracker
from geocam.geo import read_world_file, map_to_ortho_px

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True, help="video file, or 0 for the webcam"); ap.add_argument("--calib", required=True)
ap.add_argument("--ortho", required=True); ap.add_argument("--world", required=True)
ap.add_argument("--dets", default=None); ap.add_argument("--detector", default="megadetector",
                choices=["megadetector", "yolo"])
ap.add_argument("--classes", default="animal,person", help="labels to keep")
ap.add_argument("--species", default=None, help="size prior key, e.g. moose / roe_deer / person")
ap.add_argument("--conf", type=float, default=0.3); ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--out", default="demo.mp4"); ap.add_argument("--csv", default="tracks.csv")
ap.add_argument("--hfov", type=float, default=None, help="camera horizontal FOV (deg): enables PnP pose, distance and height")
ap.add_argument("--crs", default="sweref", help="sweref | lv95 | utm33 | local")
ap.add_argument("--map_half_m", type=float, default=60, help="half-size of map crop around camera")
a = ap.parse_args()

calib = GroundCalib.from_json(a.calib)
if a.hfov:
    from geocam import K_from_fov
    calib = GroundCalib.fit_pnp(*calib.pairs, K_from_fov(*calib.img_size, a.hfov), img_size=calib.img_size)
ortho = cv2.imread(a.ortho); A = read_world_file(a.world)
keep = set(a.classes.split(","))


# ------------------------------------------------------------------ detector
def load_detector():
    if a.dets:
        rows = {}
        for r in csv.DictReader(open(a.dets)):
            rows.setdefault(int(r["frame"]), []).append(
                ([float(r[k]) for k in ("x1", "y1", "x2", "y2")], float(r.get("conf", 1)), r.get("label", "animal")))
        return lambda i, img: rows.get(i, [])
    if a.detector == "megadetector":
        from PytorchWildlife.models import detection as pw_detection
        import torch
        md = pw_detection.MegaDetectorV6(device="cuda" if torch.cuda.is_available() else "cpu",
                                         pretrained=True, version="MDV6-yolov10-e")
        names = {0: "animal", 1: "person", 2: "vehicle"}

        def det(i, img):
            r = md.single_image_detection(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))["detections"]
            return [(list(b), float(c), names.get(int(k), "animal"))
                    for b, c, k in zip(r.xyxy, r.confidence, r.class_id)]
        return det
    from ultralytics import YOLO
    y = YOLO("yolov8m.pt")
    def det(i, img):
        r = y(img, verbose=False)[0]
        return [(b.tolist(), float(c), y.names[int(k)]) for b, c, k in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)]
    return det


detect = load_detector()

# ------------------------------------------------------------------ map crop
cam_EN = calib.camera_position[:2] if calib.R is not None else calib.pairs[1].mean(0)
gsd = abs(A[0, 0])


def wedge_map(w, h, reach):
    """Ground footprint (map metres) of the left/right image edges out to `reach` m."""
    pts = [tuple(cam_EN)]
    for u in (0, w - 1):
        far = None
        for v in range(h - 1, 0, -4):
            if not calib.is_below_horizon([u, v])[0]:
                break
            E, N = calib.img_to_map([u, v])[0]
            if math.hypot(E - cam_EN[0], N - cam_EN[1]) > reach:
                break
            far = (E, N)
        if far:
            pts.append(far)
    return np.array(pts)


_w, _h = calib.img_size
WM = wedge_map(_w, _h, 2 * a.map_half_m)
ctr = WM.mean(0) if len(WM) >= 3 else cam_EN          # centre the map on what the camera sees
c_px = map_to_ortho_px(A, ctr)[0]
half = int(a.map_half_m / gsd)
x0, y0 = int(c_px[0]) - half, int(c_px[1]) - half
crop = np.full((int(half * 2), int(half * 2), 3), 40, np.uint8)
sx0, sy0 = max(x0, 0), max(y0, 0)
sx1, sy1 = min(x0 + 2 * half, ortho.shape[1]), min(y0 + 2 * half, ortho.shape[0])
if sx1 > sx0 and sy1 > sy0:
    crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = ortho[sy0:sy1, sx0:sx1]


def to_crop(E, N):
    p = map_to_ortho_px(A, [E, N])[0]
    return int(p[0] - x0), int(p[1] - y0)


# ------------------------------------------------------------------ loop
cap = cv2.VideoCapture(int(a.video) if a.video.isdigit() else a.video)   # "0" = laptop webcam
fps = cap.get(cv2.CAP_PROP_FPS) or 25
W, H = int(cap.get(3)), int(cap.get(4))
mh = H
mw = int(mh * crop.shape[1] / crop.shape[0])
writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps / a.stride, (W + mw, H))
tracker = MapTracker()
out = csv.writer(open(a.csv, "w", newline=""))
out.writerow(["frame", "t", "track", "x1", "y1", "x2", "y2", "label", "conf", "E", "N", "lat", "lon",
              "sigma_m", "ground_dist_m", "height_m", "size_check", "speed_mps", "heading_deg"])
wedge = None
i = -1
while True:
    ok, img = cap.read(); i += 1
    if not ok:
        break
    if i % a.stride:
        continue
    t = i / fps
    if wedge is None:
        wedge = np.array([to_crop(*p) for p in WM], np.int32)
    dets, meas = [], []
    for b, conf, lab in detect(i, img):
        if conf < a.conf or lab not in keep:
            continue
        m = measure(calib, b, crs=a.crs, species=a.species or ("person" if lab == "person" else None))
        if not m["valid"]:
            continue
        dets.append((m["E"], m["N"], m["cov"])); meas.append((b, conf, lab, m))
    tracks = tracker.step(t, dets)
    # draw camera view
    for b, conf, lab, m in meas:
        p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
        cv2.rectangle(img, p1, p2, (0, 220, 255), 2)
        cv2.circle(img, (int((b[0] + b[2]) / 2), int(b[3])), 5, (0, 0, 255), -1)
        txt = f"{m.get('ground_dist_m', float('nan')):.1f}m h{m.get('height_m', float('nan')):.2f}"
        cv2.putText(img, txt, (p1[0], max(p1[1] - 6, 20)), 0, 0.55, (0, 220, 255), 2)
        tid = min(tracks, key=lambda tr: math.hypot(tr.x[0] - m["E"], tr.x[1] - m["N"])) if tracks else None
        out.writerow([i, f"{t:.2f}", tid.id if tid else "", *[f"{v:.1f}" for v in b], lab, f"{conf:.2f}",
                      f"{m['E']:.2f}", f"{m['N']:.2f}", f"{m['lat']:.7f}", f"{m['lon']:.7f}", f"{m['sigma_m']:.2f}",
                      f"{m.get('ground_dist_m', float('nan')):.2f}", f"{m.get('height_m', float('nan')):.2f}",
                      m.get("size_check", ""), f"{tid.speed:.2f}" if tid else "", f"{tid.heading_deg:.0f}" if tid else ""])
    # draw map view
    mv = crop.copy()
    if len(wedge) >= 3:
        ov = mv.copy(); cv2.fillPoly(ov, [cv2.convexHull(wedge)], (255, 200, 80)); mv = cv2.addWeighted(ov, 0.18, mv, 0.82, 0)
    cv2.drawMarker(mv, to_crop(*cam_EN), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 18, 2)
    for tr in tracks:
        hist = np.array([to_crop(E, N) for _, E, N in tr.history[-200:]], np.int32)
        if len(hist) > 1:
            cv2.polylines(mv, [hist], False, (0, 220, 255), 2)
        p = to_crop(tr.x[0], tr.x[1])
        r = max(int(2 * math.sqrt(max(tr.P[0, 0], tr.P[1, 1])) / gsd), 4)   # ~2-sigma circle
        cv2.circle(mv, p, r, (0, 0, 255), 2)
        if tr.speed > 0.3:
            hd = math.radians(tr.heading_deg)
            q = (int(p[0] + 30 * math.sin(hd)), int(p[1] - 30 * math.cos(hd)))
            cv2.arrowedLine(mv, p, q, (0, 0, 255), 2, tipLength=0.3)
        cv2.putText(mv, f"#{tr.id} {tr.speed:.1f}m/s", (p[0] + 8, p[1] - 8), 0, 0.45, (255, 255, 255), 1)
    mv = cv2.resize(mv, (mw, mh))
    cv2.putText(mv, "orthophoto (N up) - circle ~2 sigma", (10, 25), 0, 0.6, (255, 255, 255), 2)
    writer.write(np.hstack([img, mv]))
writer.release()
print(f"wrote {a.out} and {a.csv}")
