"""STAND-IN geo.py so the tracking/uncertainty scripts can be tried before the real geometry exists.
Assumed (not measured!) cameras: equidistant fisheye f = 560 px, centre of the 1920x1080 frame,
recorded position and heading, guessed height and tilt. Never report numbers made with this.

    python scripts/uncertainty.py --tracks results/tracks.csv --data data/flox_challenge_a_pixel_to_gps \
        --geo tests/stand_in_geo.py --out /tmp/uncertainty_test
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tracking.geo import wgs84_to_crs, crs_to_wgs84

F, CX, CY = 560.0, 960.0, 540.0
CAMS = {  # serial: (lat, lon, heading deg, height m, tilt down deg)  - height/tilt are GUESSES
    "EDGE-001-000068": (59.412076, 17.466778, 90, 1.1, 19),
    "EDGE-001-000013": (59.406689, 17.467525, 174, 0.8, 12),
    "EDGE-001-000067": (59.407008, 17.467650, 178, 0.9, 10),
}


def camera_latlon(camera):
    return CAMS[camera][:2]


def pixel_to_latlon(camera, u, v):
    lat, lon, hdg, h, tilt = CAMS[camera]
    du, dv = u - CX, v - CY
    r = math.hypot(du, dv); th = r / F
    d = np.array([math.sin(th) * du / max(r, 1e-9), math.sin(th) * dv / max(r, 1e-9), math.cos(th)])  # right, down, fwd
    y, p = math.radians(hdg), math.radians(tilt)
    fwd = np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), -math.sin(p)])
    rgt = np.array([math.cos(y), -math.sin(y), 0.0]); dwn = np.cross(fwd, rgt)
    w = d[0] * rgt + d[1] * dwn + d[2] * fwd            # ray in (east, north, up)
    if w[2] >= -1e-6:
        return float("nan"), float("nan")
    s = h / -w[2]
    E0, N0 = wgs84_to_crs(lat, lon, "EPSG:3006")
    la, lo = crs_to_wgs84(E0 + s * w[0], N0 + s * w[1], "EPSG:3006")
    return float(la), float(lo)
