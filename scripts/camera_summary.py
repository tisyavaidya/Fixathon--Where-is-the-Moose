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
for r in CamtrapPackage(a.package).summary():
    print(f"{r['id']:<40} {str(r['location'])[:28]:<28} lat {r['lat']} lon {r['lon']}  height {r['height_m']} m  "
          f"lens {r['lens_deg']} deg  {r['model']:<20} images {r['images']:>6}  {r['top_species']}")
