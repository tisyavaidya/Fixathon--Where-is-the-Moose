"""Fetch a free Dutch aerial photo (PDOK Luchtfoto, CC BY 4.0) around a camera
-> ortho.png + ortho.pgw (+ ortho.crs.json), ready for click_calib.py.

Run on your own Mac (needs internet):  pip install requests
    python scripts/fetch_pdok.py --lat 52.35 --lon 4.53 --half 40 --out data/ortho_cam1
or straight from a Camtrap DP package:
    python scripts/fetch_pdok.py --package data/pilot2 --deployment <deploymentID> --half 40 --out data/ortho_cam1

Tries ETRS89/UTM 31N (EPSG:25831, matches the team's contract) first, then Dutch RD New
(EPSG:28992, needs `pip install pyproj` later). Layer default: Actueel_orthoHR (≈8 cm);
use --layer Actueel_ortho25 if HR is missing.
Credit in the video: "Luchtfoto © Beeldmateriaal Nederland / PDOK, CC BY 4.0".
"""
import argparse, io, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import requests
import numpy as np, cv2
from geocam.geo import wgs84_to_crs

URL = "https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0"
ap = argparse.ArgumentParser()
ap.add_argument("--lat", type=float); ap.add_argument("--lon", type=float)
ap.add_argument("--package"); ap.add_argument("--deployment")
ap.add_argument("--half", type=float, default=40, help="half-size of the square in metres")
ap.add_argument("--res", type=float, default=0.08, help="metres per pixel")
ap.add_argument("--layer", default="Actueel_orthoHR"); ap.add_argument("--out", default="ortho")
a = ap.parse_args()
if a.package:
    from geocam.camtrap import CamtrapPackage
    info = CamtrapPackage(a.package).deployment_info(a.deployment)
    a.lat, a.lon = info["lat"], info["lon"]
    print(f"deployment {a.deployment}: {a.lat}, {a.lon} (uncertainty {info['uncertainty_m']} m), "
          f"height {info['height_m']} m, lens {info['lens_deg']} deg")
size = int(2 * a.half / a.res)
for crs in ("EPSG:25831", "EPSG:28992"):
    try:
        E, N = wgs84_to_crs(a.lat, a.lon, crs)
    except ImportError:
        print("pyproj needed for", crs); continue
    bbox = (E - a.half, N - a.half, E + a.half, N + a.half)
    q = dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetMap", LAYERS=a.layer, STYLES="", CRS=crs,
             BBOX=",".join(f"{v:.3f}" for v in bbox), WIDTH=size, HEIGHT=size, FORMAT="image/png")
    r = requests.get(URL, params=q, timeout=60)
    if r.ok and r.headers.get("content-type", "").startswith("image"):
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.std() < 2:
            print(f"{crs}: empty image, trying next"); continue
        cv2.imwrite(a.out + ".png", img)
        open(a.out + ".pgw", "w").write(f"{a.res}\n0\n0\n{-a.res}\n{bbox[0] + a.res/2}\n{bbox[3] - a.res/2}\n")
        json.dump(dict(crs=crs, layer=a.layer, camera_lat=a.lat, camera_lon=a.lon,
                       camera_E=E, camera_N=N, credit="Luchtfoto Beeldmateriaal Nederland / PDOK, CC BY 4.0"),
                  open(a.out + ".crs.json", "w"), indent=1)
        print(f"wrote {a.out}.png/.pgw/.crs.json in {crs}, {size}x{size}px at {a.res} m/px "
              f"(camera at the image centre)")
        break
    print(f"{crs}: server said {r.status_code} {r.text[:200]!r}")
else:
    sys.exit("no image - try --layer Actueel_ortho25, or check the layer names in the GetCapabilities XML")
