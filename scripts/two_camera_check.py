"""Two cameras, same trees: 000067 stands about 36 m north of 000013 and both face south.
Click the base of the same trunks in both cameras' frames; each camera maps its click to
the ground; the gap between the two map points is a real accuracy number.

    python scripts/two_camera_check.py --trees calib/shared_trees.csv \
        --calib_a results/EDGE-001-000013/calib_fitted.json --calib_b results/EDGE-001-000067/calib_fitted.json \
        --out results/two_camera_check.csv

shared_trees.csv: tree_id, camera (a or b), u, v   (trunk base pixel, 1920x1080)
"""
import argparse, csv, json, math, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam.fisheye import FisheyeCalib

ap = argparse.ArgumentParser()
ap.add_argument("--trees", required=True); ap.add_argument("--calib_a", required=True); ap.add_argument("--calib_b", required=True)
ap.add_argument("--out", default="results/two_camera_check.csv")
a = ap.parse_args()
ca, cb = FisheyeCalib.from_json(a.calib_a), FisheyeCalib.from_json(a.calib_b)
pts = defaultdict(dict)
for r in csv.DictReader(open(a.trees)):
    c = ca if r["camera"].strip().lower() == "a" else cb
    pts[r["tree_id"]][r["camera"].strip().lower()] = c.img_to_map([float(r["u"]), float(r["v"])])[0]
rows = []
for tid, d in pts.items():
    if "a" in d and "b" in d and np.all(np.isfinite(d["a"])) and np.all(np.isfinite(d["b"])):
        rows.append(dict(tree_id=tid, gap_m=round(float(np.linalg.norm(d["a"] - d["b"])), 2),
                         dist_from_a_m=round(float(np.linalg.norm(d["a"] - ca.camera_position[:2])), 1),
                         dist_from_b_m=round(float(np.linalg.norm(d["b"] - cb.camera_position[:2])), 1)))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out, "w", newline="") as f:
    if rows:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
summ = dict(n_trees=len(rows), median_gap_m=float(np.median([r["gap_m"] for r in rows])) if rows else None,
            cameras_distance_m=round(float(np.linalg.norm(ca.camera_position[:2] - cb.camera_position[:2])), 1),
            note="gap combines both cameras' errors")
json.dump(summ, open(os.path.splitext(a.out)[0] + "_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1)); [print(r) for r in rows]
