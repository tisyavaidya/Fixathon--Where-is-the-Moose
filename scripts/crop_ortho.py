"""Crop a GeoTIFF orthophoto (SWISSIMAGE 10 cm LV95 tile, Lantmäteriet SWEREF tile, ...)
around a point -> PNG + world file, for click_calib.py / run_pipeline.py.
Needs: pip install rasterio   (or do the same in QGIS: Export > Save as image + world file)

    python scripts/crop_ortho.py --tif swissimage_tile.tif --E 2683xxx --N 1247xxx --half 60 --out eth
"""
import argparse
import numpy as np, cv2, rasterio
from rasterio.windows import from_bounds
ap = argparse.ArgumentParser()
ap.add_argument("--tif", nargs="+", required=True, help="one or more tiles (first one containing the box is used)")
ap.add_argument("--E", type=float, required=True); ap.add_argument("--N", type=float, required=True)
ap.add_argument("--half", type=float, default=60); ap.add_argument("--out", default="ortho")
a = ap.parse_args()
box = (a.E - a.half, a.N - a.half, a.E + a.half, a.N + a.half)
for t in a.tif:
    with rasterio.open(t) as src:
        b = src.bounds
        if not (b.left <= box[0] and b.right >= box[2] and b.bottom <= box[1] and b.top >= box[3]):
            continue
        win = from_bounds(*box, transform=src.transform)
        img = src.read([1, 2, 3], window=win)
        tr = src.window_transform(win)
        cv2.imwrite(a.out + ".png", cv2.cvtColor(np.moveaxis(img, 0, -1), cv2.COLOR_RGB2BGR))
        open(a.out + ".pgw", "w").write(f"{tr.a}\n{tr.d}\n{tr.b}\n{tr.e}\n{tr.c + tr.a/2}\n{tr.f + tr.e/2}\n")
        print(f"wrote {a.out}.png/.pgw ({img.shape[2]}x{img.shape[1]} px, {tr.a:.3f} m/px)")
        break
else:
    print("box not fully inside any tile - pass the neighbouring tiles too, or merge them in QGIS")
