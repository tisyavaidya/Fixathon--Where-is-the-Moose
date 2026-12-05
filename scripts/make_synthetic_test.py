"""Build a SYNTHETIC end-to-end test case (for checking the code only):
a fake 'orthophoto' + world file, a camera video rendered from it with a walking
figure, noisy clicked landmark pairs, detections, and a validation CSV.
Then:  python scripts/run_pipeline.py --video synth/cam.mp4 --calib synth/calib.json \
          --ortho synth/ortho.png --world synth/ortho.pgw --dets synth/dets.csv \
          --classes person --species person --hfov 66 --out synth/demo.mp4 --csv synth/tracks.csv
       python scripts/evaluate.py --calib synth/calib.json --val synth/val.csv --hfov 66 \
          --cam_heading 0 --out synth/eval
"""
import csv, math, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam import GroundCalib, K_from_fov

D = os.path.join(os.path.dirname(__file__), "..", "synth"); os.makedirs(D, exist_ok=True)
rng = np.random.default_rng(1)
GSD, S = 0.25, 480                        # 0.25 m/px, 120 m square
E_ul, N_ul = 650000.0 - 60, 6600000.0 + 100   # camera at (650000, 6600000), looking north
ortho = np.full((S, S, 3), (60, 110, 70), np.uint8)
ortho = cv2.add(ortho, rng.integers(0, 25, (S, S, 3), dtype=np.uint8))
cv2.line(ortho, (100, S), (260, 0), (150, 160, 170), 14)                  # a gravel road
for _ in range(60):                                                         # bushes / rocks
    c = tuple(int(v) for v in rng.integers(0, S, 2)); cv2.circle(ortho, c, int(rng.integers(3, 9)), (30, 70, 40), -1)
cv2.imwrite(f"{D}/ortho.png", ortho)
open(f"{D}/ortho.pgw", "w").write(f"{GSD}\n0\n0\n{-GSD}\n{E_ul}\n{N_ul}\n")

W, H = 1280, 720
K = K_from_fov(W, H, 66.0)
p = math.radians(6); hcam = 1.6
fwd = np.array([0, math.cos(p), -math.sin(p)]); right = np.array([1.0, 0, 0])
R = np.vstack([right, np.cross(fwd, right), fwd]); C = np.array([650000.0, 6600000.0, hcam])


def proj(X):
    Xc = (np.atleast_2d(X) - C) @ R.T; uv = Xc @ K.T; return uv[:, :2] / uv[:, 2:3]


def ortho_px(E, N):
    return np.c_[(np.asarray(E) - E_ul) / GSD, (N_ul - np.asarray(N)) / GSD]


# render camera view = orthophoto warped onto the ground plane
gE = np.array([E_ul, E_ul + S * GSD, E_ul + S * GSD, E_ul]); gN = np.array([N_ul - 40, N_ul - 40, N_ul - 99, N_ul - 99])
src = ortho_px(gE, gN).astype(np.float32); dst = proj(np.c_[gE, gN, np.zeros(4)]).astype(np.float32)
Hw = cv2.getPerspectiveTransform(src, dst)
bg = cv2.warpPerspective(ortho, Hw, (W, H), borderValue=(200, 170, 140))

# landmarks (10, near->far) with click noise
r = rng.uniform(5, 55, 10); a = np.radians(rng.uniform(-26, 26, 10))
LE, LN = C[0] + r * np.sin(a), C[1] + r * np.cos(a)
cam_click = proj(np.c_[LE, LN, np.zeros(10)]) + rng.normal(0, 2, (10, 2))
map_click = np.c_[LE, LN] + rng.normal(0, 0.3, (10, 2))
GroundCalib.fit(cam_click, map_click, img_size=(W, H)).to_json(f"{D}/calib.json")

# walking figure: 15 s at 10 fps, then 8 "stops" for validation
vw = cv2.VideoWriter(f"{D}/cam.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
dets = csv.writer(open(f"{D}/dets.csv", "w", newline="")); dets.writerow(["frame", "x1", "y1", "x2", "y2", "conf", "label"])
val = csv.writer(open(f"{D}/val.csv", "w", newline="")); val.writerow(["id", "x1", "y1", "x2", "y2", "true_E", "true_N", "truth_source"])
start = np.array([C[0] - 6, C[1] + 14]); hd = math.radians(35)
for i in range(150):
    pos = start + 1.4 * (i / 10) * np.array([math.sin(hd), math.cos(hd)])
    foot = proj(np.r_[pos, 0])[0]; top = proj(np.r_[pos, 1.75])[0]
    wpx = K[0, 0] * 0.5 / np.linalg.norm(np.r_[pos, 0] - C)
    b = [foot[0] - wpx / 2, top[1], foot[0] + wpx / 2, foot[1]]
    img = bg.copy(); cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (40, 40, 200), -1)
    vw.write(img)
    jb = np.array(b) + rng.normal(0, 3, 4)
    dets.writerow([i, *[f"{v:.1f}" for v in jb], 0.9, "person"])
vw.release()
for j in range(8):
    rr, aa = rng.uniform(5, 50), math.radians(rng.uniform(-22, 22))
    pos = np.array([C[0] + rr * math.sin(aa), C[1] + rr * math.cos(aa)])
    foot = proj(np.r_[pos, 0])[0]; top = proj(np.r_[pos, 1.75])[0]; wpx = K[0, 0] * 0.5 / rr
    b = np.array([foot[0] - wpx / 2, top[1], foot[0] + wpx / 2, foot[1]]) + rng.normal(0, 3, 4)
    val.writerow([j, *[f"{v:.1f}" for v in b], f"{pos[0]:.2f}", f"{pos[1]:.2f}", "synthetic"])
print("synthetic test case written to", D)
