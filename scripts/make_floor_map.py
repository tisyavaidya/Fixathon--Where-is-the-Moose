"""Make a metric 'orthophoto' of a flat indoor floor (no aerial image needed).

You give named floor points measured in metres (tile grid, floor plan, or
measured with a known-length object) -> draws a top-down map PNG + world file,
so click_calib.py / run_pipeline.py / evaluate.py work unchanged.

    python scripts/make_floor_map.py --points floor_points.csv --out hall --res 0.02

floor_points.csv:  name,x_m,y_m      (x = right, y = away from the camera wall)
Optional --origin_E/--origin_N shift the local frame to real SWEREF 99 TM
coordinates of the hall corner so lat/lon output is meaningful.
"""
import argparse, csv
import numpy as np, cv2
ap = argparse.ArgumentParser()
ap.add_argument("--points", required=True); ap.add_argument("--out", default="hall")
ap.add_argument("--res", type=float, default=0.02, help="metres per pixel")
ap.add_argument("--grid", type=float, default=1.0, help="grid line spacing (m)")
ap.add_argument("--origin_E", type=float, default=0.0); ap.add_argument("--origin_N", type=float, default=0.0)
a = ap.parse_args()
P = [(r["name"], float(r["x_m"]), float(r["y_m"])) for r in csv.DictReader(open(a.points))]
xs, ys = [p[1] for p in P], [p[2] for p in P]
x0, x1, y0, y1 = min(xs) - 2, max(xs) + 2, min(ys) - 2, max(ys) + 2
W, H = int((x1 - x0) / a.res), int((y1 - y0) / a.res)
img = np.full((H, W, 3), 235, np.uint8)
px = lambda x, y: (int((x - x0) / a.res), int((y1 - y) / a.res))
for g in np.arange(np.floor(x0), x1, a.grid):
    cv2.line(img, px(g, y0), px(g, y1), (200, 200, 200), 1)
for g in np.arange(np.floor(y0), y1, a.grid):
    cv2.line(img, px(x0, g), px(x1, g), (200, 200, 200), 1)
for n, x, y in P:
    cv2.drawMarker(img, px(x, y), (30, 30, 200), cv2.MARKER_CROSS, 18, 2)
    cv2.putText(img, n, (px(x, y)[0] + 6, px(x, y)[1] - 6), 0, 0.5, (30, 30, 30), 1)
cv2.imwrite(f"{a.out}.png", img)
open(f"{a.out}.pgw", "w").write(f"{a.res}\n0\n0\n{-a.res}\n{x0 + a.origin_E + a.res/2}\n{y1 + a.origin_N - a.res/2}\n")
print(f"wrote {a.out}.png + {a.out}.pgw ({W}x{H}px); click the crosses in click_calib.py")
