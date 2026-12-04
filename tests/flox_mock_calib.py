"""MOCK calibration for a Flox camera (assumed camera + simulated landmark clicks + flat fake
ortho) so flox_measure.py and the app can be exercised on the REAL clips before anyone has
clicked real landmarks. Outputs are code checks only - never report them as results.

    python tests/flox_mock_calib.py --out /tmp/floxmock
    python scripts/flox_measure.py --data data/flox_challenge_a_pixel_to_gps --camera EDGE-001-000068 \
        --calib /tmp/floxmock/calib_068.json --ortho /tmp/floxmock/ortho_068 --out /tmp/floxmock/results/EDGE-001-000068
"""
import argparse, csv, json, math, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam.fisheye import FisheyeCalib
from geocam.geo import wgs84_to_crs, crs_to_wgs84
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/tmp/floxmock"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(1)
E, N = wgs84_to_crs(59.412076, 17.466778, "EPSG:3006")
true = FisheyeCalib(560, 0, 92, 19, 0.5, 1.0, 1.5, -2.0, (E, N), (1920, 1080))   # assumed, not measured
pts = []
while len(pts) < 8:
    r = rng.uniform(5, 120); ang = math.radians(92 + rng.uniform(-60, 60))
    EN = np.array([E, N]) + true.C[:2] + r * np.array([math.sin(ang), math.cos(ang)])
    uv = true.project_map(EN)[0]
    if 100 < uv[0] < 1820 and 0 < uv[1] < 1080:
        pts.append(((uv + rng.normal(0, 2, 2)).tolist(), (EN + rng.normal(0, 0.3, 2)).tolist()))
json.dump(dict(H=np.eye(3).tolist(), origin=[E, N], img_size=[1920, 1080], K=None,
               pairs=[[p[0] for p in pts], [p[1] for p in pts]]), open(f"{a.out}/calib_068.json", "w"))
with open(f"{a.out}/EDGE-001-000068_landmarks.csv", "w", newline="") as f:      # the team's CSV format
    w = csv.writer(f); w.writerow(["name", "u", "v", "lat", "lon"])
    for i, (uv, en) in enumerate(pts):
        lat, lon = crs_to_wgs84(en[0], en[1], "EPSG:3006"); w.writerow([f"lm{i}", uv[0], uv[1], lat, lon])
json.dump(dict(f=560.0, k1=0.0, cx=960.0, cy=540.0, method="MOCK"), open(f"{a.out}/lens.json", "w"))
# forest pair 000013 (south of) 000067, both facing ~south: mock calibrations + shared trunk bases
E13, N13 = wgs84_to_crs(59.406689, 17.467525, "EPSG:3006"); E67, N67 = wgs84_to_crs(59.407008, 17.467650, "EPSG:3006")
c13 = FisheyeCalib(560, 0, 176, 12, 0, 0.8, 1.0, 1.5, (E13, N13), (1920, 1080), crs="EPSG:3006")
c67 = FisheyeCalib(560, 0, 175, 10, 1, 0.9, -1.0, 0.5, (E67, N67), (1920, 1080), crs="EPSG:3006")
c13.to_json(f"{a.out}/calib_013_true.json"); c67.to_json(f"{a.out}/calib_067_true.json")
with open(f"{a.out}/shared_trees.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["tree_id", "camera", "u", "v"])
    for k in range(6):
        T = np.array([E13 + rng.uniform(-12, 12), N13 - rng.uniform(4, 25)])
        for tag, c in (("a", c13), ("b", c67)):
            uv = c.project_map(T)[0] + rng.normal(0, 3, 2); w.writerow([f"tree{k}", tag, uv[0], uv[1]])
res, half = 0.15, 150
cv2.imwrite(f"{a.out}/ortho_068.png", np.full((int(2 * half / res),) * 2 + (3,), (90, 130, 90), np.uint8))
open(f"{a.out}/ortho_068.pgw", "w").write(f"{res}\n0\n0\n{-res}\n{E - half}\n{N + half}\n")
json.dump(dict(crs="EPSG:3006", credit="MOCK"), open(f"{a.out}/ortho_068.crs.json", "w"))
print("mock calibration written to", a.out)
