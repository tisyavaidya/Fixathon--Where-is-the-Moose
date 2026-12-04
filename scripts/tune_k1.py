"""Find the radial distortion k1 of the 100 deg wide lens by eye: writes one undistorted
copy of a frame per k1 value, with a straight-line grid on top. Pick the k1 where fence
posts, tree trunks and path edges look straight; pass it as --k1 to dunes_measure.py.

    python scripts/tune_k1.py --image data/pilot2/media/<cam100>/<img>.JPG --hfov 100 --out results/k1_check
"""
import argparse, os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam import K_from_fov
ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True); ap.add_argument("--hfov", type=float, default=100)
ap.add_argument("--k1", type=float, nargs="+", default=[0, -0.1, -0.2, -0.3, -0.4])
ap.add_argument("--out", default="k1_check")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
img = cv2.imread(a.image); H, W = img.shape[:2]; K = K_from_fov(W, H, a.hfov)
for k in a.k1:
    u = cv2.undistort(img, K, np.array([k, 0, 0, 0.0]))
    for x in range(0, W, W // 12):
        cv2.line(u, (x, 0), (x, H), (0, 255, 255), 1)
    for y in range(0, H, H // 8):
        cv2.line(u, (0, y), (W, y), (0, 255, 255), 1)
    cv2.putText(u, f"k1 = {k}", (20, 50), 0, 1.5, (0, 0, 255), 3)
    cv2.imwrite(os.path.join(a.out, f"k1_{k:+.2f}.jpg"), u)
print(f"wrote {len(a.k1)} images to {a.out}/ - pick the straightest")
