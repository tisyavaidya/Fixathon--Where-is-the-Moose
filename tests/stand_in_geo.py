"""STAND-IN geo.py so the tracking/uncertainty scripts can be tried before the real geometry exists.
Cameras from Flox's answers where we have them: 110 deg field of view (equidistant fisheye, taken
across the 1920 px width -> f = 960 / rad(55) ~ 1000 px), mounted 6-8 ft high (~2.1 m), GPS position
set with a phone / Google Maps, recorded heading. Tilt is a GUESS (field camera: tree line at row ~350
-> ~11 deg down). Never report numbers made with this.

    python scripts/uncertainty.py --tracks results/tracks.csv --data data/flox_challenge_a_pixel_to_gps \
        --geo tests/stand_in_geo.py --out /tmp/uncertainty_test
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tracking.geo import wgs84_to_crs, crs_to_wgs84

F, CX, CY = 960.0 / __import__("math").radians(55), 960.0, 540.0
CAMS = {  # serial: (lat, lon, heading deg, height m, tilt down deg)  - tilt is a GUESS
    "EDGE-001-000068": (59.412076, 17.466778, 90, 2.1, 11),
    "EDGE-001-000013": (59.406689, 17.467525, 174, 2.1, 15),
    "EDGE-001-000067": (59.407008, 17.467650, 178, 2.1, 15),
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
