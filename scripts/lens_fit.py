"""Fit the Flox fisheye lens from straight lines (plumb-line method) -> calib/lens.json,
plus before/after images for the video (fisheye frame vs. undistorted view).

    python scripts/lens_fit.py --lines calib/lines.json --out calib/lens.json \
        --preview data/flox_frames/EDGE-001-000068_background.jpg

One lens model serves all three cameras (same Flox device). If the fit is poor
(lines still bent), fall back to a fixed field of view: --fixed_fov 150 or 180.
"""
import argparse, json, math, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam.fisheye import fit_lens_plumbline, undistort_view
ap = argparse.ArgumentParser()
ap.add_argument("--lines"); ap.add_argument("--out", default="calib/lens.json")
ap.add_argument("--preview", nargs="*", default=[]); ap.add_argument("--fit_center", action="store_true")
ap.add_argument("--no_k1", action="store_true")
ap.add_argument("--fixed_fov", type=float, help="fallback: equidistant lens whose full image WIDTH spans this many degrees")
ap.add_argument("--img_size", type=int, nargs=2, default=[1920, 1080])
a = ap.parse_args()
W, H = a.img_size
if a.fixed_fov:
    lens = dict(f=(W / 2) / math.radians(a.fixed_fov / 2), k1=0.0, cx=W / 2, cy=H / 2, method=f"fixed fov {a.fixed_fov}")
else:
    L = json.load(open(a.lines))
    lens = fit_lens_plumbline([l["points"] for l in L], (W, H), fit_center=a.fit_center, fit_k1=not a.no_k1)
    lens["method"] = "plumb-line"
json.dump(lens, open(a.out, "w"), indent=1)
print(json.dumps(lens, indent=1))
for p in a.preview:
    img = cv2.imread(p)
    und = undistort_view(img, lens, out_fov_deg=110)
    both = np.hstack([cv2.resize(img, (960, 540)), cv2.resize(und, (960, 540))])
    cv2.putText(both, "fisheye", (20, 40), 0, 1.2, (255, 255, 255), 3)
    cv2.putText(both, "undistorted (straight lines straight)", (980, 40), 0, 1.2, (255, 255, 255), 3)
    out = os.path.splitext(p)[0] + "_undistorted.jpg"
    cv2.imwrite(out, both); print("preview:", out)
