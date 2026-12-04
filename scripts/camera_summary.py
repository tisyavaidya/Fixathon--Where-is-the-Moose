"""List the cameras (deployments) of a Camtrap DP package to pick 2-3 for the demo.

    python scripts/camera_summary.py --package data/pilot2
Prints location, height, lens, model, #images and top species per camera.
Prefer: regular 52 deg lens (the 100 deg wide lens has strong distortion), open ground,
many animal images, landmarks that are also visible on the aerial photo.
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam.camtrap import CamtrapPackage
ap = argparse.ArgumentParser(); ap.add_argument("--package", required=True); a = ap.parse_args()
rows = CamtrapPackage(a.package).summary()
# pair cameras that stand at the same spot (52 deg regular + 100 deg wide lens)
import math
for r in rows:
    mates = [q["id"] for q in rows if q is not r and q["lat"] and r["lat"] and
             math.hypot((q["lat"] - r["lat"]) * 111320, (q["lon"] - r["lon"]) * 111320 * math.cos(math.radians(r["lat"]))) < 5]
    r["paired_with"] = ",".join(mates)
for r in rows:
    print(f"{r['id']:<40} {str(r['location'])[:28]:<28} lat {r['lat']} lon {r['lon']}  height {r['height_m']} m  "
          f"lens {r['lens_deg']} deg  {r['model']:<20} images {r['images']:>6}  {r['top_species']}  pair: {r['paired_with'] or '-'}")
