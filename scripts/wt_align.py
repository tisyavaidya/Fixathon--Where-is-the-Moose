"""Step 3 - put WILDTRACK ground truth onto the SWISSIMAGE map (LV95, EPSG:2056).

The ground truth lives in the dataset's own frame; your calibration lives in LV95.
We link them with a few points clicked in a DIFFERENT camera than the one you
evaluate (so evaluation clicks and alignment clicks are independent):

    python scripts/click_calib.py --frame wt_c2/frame.png --ortho eth.png --world eth.pgw --out align_c2.json
    python scripts/wt_align.py --root Wildtrack --align_cam 2 --align_pairs align_c2.json \
        --val wt_c1/val_wt.csv --true_cam wt_c1/true_camera_wt.json --out wt_c1

Fits a 2D rigid(+scale) transform dataset-map -> LV95 using the alignment
camera's TRUE calibration to lift its clicked pixels to the dataset ground.
Writes val_map.csv and true_camera_map.json (inputs for evaluate.py).
"""
import argparse, csv, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam import GroundCalib
from geocam.wildtrack import WTCamera

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--align_cam", type=int, required=True)
ap.add_argument("--align_pairs", required=True); ap.add_argument("--val", required=True)
ap.add_argument("--true_cam", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--allow_scale", action="store_true", help="fit scale too (should come out ~1.0)")
a = ap.parse_args()

cam = WTCamera(a.root, a.align_cam)
pairs = GroundCalib.from_json(a.align_pairs).pairs
src = cam.pixel_to_map(pairs[0])          # dataset map frame (m)
dst = pairs[1]                            # LV95 (m)

# Umeyama similarity (no reflection)
ms, md = src.mean(0), dst.mean(0)
S, D = src - ms, dst - md
U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
Rr = U @ np.diag([1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
sc = (sig.sum() / (S**2).sum() * len(src)) if a.allow_scale else 1.0
tr = md - sc * Rr @ ms
f = lambda P: (sc * (np.atleast_2d(P) @ Rr.T)) + tr
res = np.linalg.norm(f(src) - dst, axis=1)
rot = math.degrees(math.atan2(Rr[1, 0], Rr[0, 0]))
print(f"alignment: rotation {rot:.2f} deg, scale {sc:.4f}, residuals median {np.median(res):.2f} m, "
      f"max {res.max():.2f} m over {len(res)} points")
if np.median(res) > 1.0:
    print("  WARNING: residuals > 1 m - re-click, or ground features differ between years")

rows = list(csv.DictReader(open(a.val)))
P = f(np.array([[float(r["true_E"]), float(r["true_N"])] for r in rows]))
with open(os.path.join(a.out, "val_map.csv"), "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader()
    for r, p in zip(rows, P):
        r["true_E"], r["true_N"] = f"{p[0]:.3f}", f"{p[1]:.3f}"; w.writerow(r)

tc = json.load(open(a.true_cam))
E, N = f([tc["E"], tc["N"]])[0]
tc.update(E=float(E), N=float(N), heading_deg=(tc["heading_deg"] - rot) % 360, frame="LV95",
          align=dict(R=Rr.tolist(), t=tr.tolist(), scale=sc, residual_median_m=float(np.median(res))))
json.dump(tc, open(os.path.join(a.out, "true_camera_map.json"), "w"), indent=1)
print(f"wrote {a.out}/val_map.csv and true_camera_map.json")
