"""Step 1 - turn one WILDTRACK camera into a "trail camera" test case.

    python scripts/wt_prepare.py --root Wildtrack --cam 1 --out wt_c1

Writes to --out:
  frame.png            first frame, for clicking landmarks against SWISSIMAGE (click_calib.py)
  cam.mp4              the image subset as a 2 fps video (input for run_pipeline.py)
  dets_gt.csv          ground-truth boxes as "detections" (isolates geometry error from detector error)
  val_wt.csv           every visible person: bbox + true position in the dataset map frame (m)
  true_camera_wt.json  true camera position/height/heading/hfov from the dataset calibration
  calib_bestcase.json  BEST-CASE calibration: N landmarks with the dataset's own ground
                       coordinates (+2 px click noise) - an upper bound, report separately
  wt_ground.png/.pgw   a plain top-down grid map of the dataset frame (demo without orthophoto)
"""
import argparse, csv, json, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam import GroundCalib
from geocam.wildtrack import WTCamera, load_annotations, pos_to_xy, frame_path, sanity_check

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--cam", type=int, default=1)
ap.add_argument("--out", default="wt_c1"); ap.add_argument("--n_landmarks", type=int, default=8)
ap.add_argument("--click_px", type=float, default=2.0); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(a.seed)

cam = WTCamera(a.root, a.cam)
ann = load_annotations(a.root)
fids = sorted(ann)
img0 = cv2.imread(frame_path(a.root, a.cam, fids[0]))
H, W = img0.shape[:2]
cv2.imwrite(os.path.join(a.out, "frame.png"), img0)

err = sanity_check(cam, ann)
print(f"[sanity] GT ground point vs bbox bottom-centre: median {err:.1f} px "
      f"({'OK' if err < 25 else 'LARGE - check positionID convention / calibration files'})")

# video + GT detections + validation rows
vw = cv2.VideoWriter(os.path.join(a.out, "cam.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 2, (W, H))
df = open(os.path.join(a.out, "dets_gt.csv"), "w", newline="")
dw = csv.writer(df)
dw.writerow(["frame", "x1", "y1", "x2", "y2", "conf", "label"])
vf = open(os.path.join(a.out, "val_wt.csv"), "w", newline="")
vwr = csv.writer(vf)
vwr.writerow(["id", "frame", "vid_idx", "person", "x1", "y1", "x2", "y2", "true_E", "true_N", "truth_source"])
n, vi = 0, -1
for fid in fids:
    img = cv2.imread(frame_path(a.root, a.cam, fid))
    if img is None:
        print(f"missing frame {fid} for camera {a.cam} - skipped")
        continue
    vw.write(img); vi += 1             # vi = index of the frame IN THE VIDEO (missing frames are not written)
    for person, pid, views in ann[fid]:
        b = views.get(a.cam - 1)
        if b is None:
            continue
        E, N = cam.world_to_map([[*pos_to_xy(pid), 0]])[0]
        dw.writerow([vi, *[f"{x:.1f}" for x in b], 1.0, "person"])
        vwr.writerow([n, fid, vi, person, *[f"{x:.1f}" for x in b], f"{E:.3f}", f"{N:.3f}", "wildtrack"])
        n += 1
vw.release(); vf.close(); df.close()

# true camera
C = cam.center_map
tc = dict(E=float(C[0]), N=float(C[1]), height=float(C[2]), heading_deg=cam.heading_map_deg,
          hfov_deg=cam.hfov_deg(W), img_size=[W, H], frame="wildtrack_map", camera=a.cam)
json.dump(tc, open(os.path.join(a.out, "true_camera_wt.json"), "w"), indent=1)

# best-case landmarks: sample the annotated area, keep points visible in this camera
allxy = np.array([cam.world_to_map([[*pos_to_xy(p), 0]])[0] for rows in ann.values() for _, p, _ in rows])
cand = allxy[rng.choice(len(allxy), min(4000, len(allxy)), replace=False)]
uv, z = cam.project_map(cand)
ok = (z > 0) & (uv[:, 0] > 10) & (uv[:, 0] < W - 10) & (uv[:, 1] > 10) & (uv[:, 1] < H - 10)
cand, uv = cand[ok], uv[ok]
# spread: farthest-point sampling in the image
sel = [int(rng.integers(len(uv)))]
for _ in range(min(a.n_landmarks, len(uv)) - 1):
    d = np.min(np.linalg.norm(uv[:, None] - uv[sel][None], axis=2), axis=1)
    sel.append(int(np.argmax(d)))
cam_px = uv[sel] + rng.normal(0, a.click_px, (len(sel), 2))
GroundCalib.fit(cam_px, cand[sel], img_size=(W, H)).to_json(os.path.join(a.out, "calib_bestcase.json"))

# plain grid map of the dataset frame
res = 0.05
x0, x1 = allxy[:, 0].min() - 3, allxy[:, 0].max() + 3
y0, y1 = min(allxy[:, 1].min(), C[1]) - 3, max(allxy[:, 1].max(), C[1]) + 3
x0, x1 = min(x0, C[0] - 3), max(x1, C[0] + 3)
gw, gh = int((x1 - x0) / res), int((y1 - y0) / res)
g = np.full((gh, gw, 3), 235, np.uint8)
for xv in np.arange(np.ceil(x0), x1):
    c = int((xv - x0) / res); cv2.line(g, (c, 0), (c, gh), (205, 205, 205), 1)
for yv in np.arange(np.ceil(y0), y1):
    r = int((y1 - yv) / res); cv2.line(g, (0, r), (gw, r), (205, 205, 205), 1)
cv2.imwrite(os.path.join(a.out, "wt_ground.png"), g)
open(os.path.join(a.out, "wt_ground.pgw"), "w").write(f"{res}\n0\n0\n{-res}\n{x0 + res/2}\n{y1 - res/2}\n")

print(f"camera {a.cam}: {W}x{H}, hfov {tc['hfov_deg']:.1f} deg, height {tc['height']:.2f} m, "
      f"{n} visible person-boxes over {len(fids)} frames -> {a.out}/")
