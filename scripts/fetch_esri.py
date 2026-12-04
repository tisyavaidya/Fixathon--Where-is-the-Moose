"""Fetch an aerial photo around a camera from Esri World Imagery, already reprojected to
SWEREF 99 TM (EPSG:3006), as ortho.png + ortho.pgw + ortho.crs.json.
Run on your own Mac (needs internet):  pip install requests

    python scripts/fetch_esri.py --lat 59.412076 --lon 17.466778 --half 120 --out data/ortho_068

LICENCE: check Esri's terms before showing the image in a public video; credit
"Esri, Maxar, Earthstar Geographics". The open alternative for Sweden is Lantmäteriet
Ortofoto (order on Geotorget, then download a GeoTIFF and crop with scripts/crop_ortho.py).
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import requests, numpy as np, cv2
from tracking.geo import wgs84_to_crs
ap = argparse.ArgumentParser()
ap.add_argument("--lat", type=float, required=True); ap.add_argument("--lon", type=float, required=True)
ap.add_argument("--half", type=float, default=120); ap.add_argument("--res", type=float, default=0.15)
ap.add_argument("--out", default="ortho"); a = ap.parse_args()
E, N = wgs84_to_crs(a.lat, a.lon, "EPSG:3006")
bbox = (E - a.half, N - a.half, E + a.half, N + a.half)
size = min(int(2 * a.half / a.res), 4000)
res = 2 * a.half / size
r = requests.get("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export",
                 params=dict(bbox=",".join(f"{v:.2f}" for v in bbox), bboxSR=3006, imageSR=3006,
                             size=f"{size},{size}", format="png", f="image"), timeout=90)
img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR) if r.ok else None
if img is None:
    sys.exit(f"failed: {r.status_code} {r.text[:200]!r}")
cv2.imwrite(a.out + ".png", img)
open(a.out + ".pgw", "w").write(f"{res}\n0\n0\n{-res}\n{bbox[0] + res/2}\n{bbox[3] - res/2}\n")
json.dump(dict(crs="EPSG:3006", camera_lat=a.lat, camera_lon=a.lon, camera_E=E, camera_N=N,
               credit="Esri World Imagery (Esri, Maxar, Earthstar Geographics) - check licence"),
          open(a.out + ".crs.json", "w"), indent=1)
print(f"wrote {a.out}.png ({size}x{size}, {res:.3f} m/px, EPSG:3006) - camera at the image centre")
