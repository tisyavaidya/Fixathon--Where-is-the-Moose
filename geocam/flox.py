"""pixel_to_latlon(camera, u, v) for the Flox cameras (fitted calib in calib/ or results/)."""
from __future__ import annotations
import csv, os
import numpy as np
from .fisheye import FisheyeCalib
from .geo import crs_to_wgs84, wgs84_to_crs

_CACHE = {}


def load_camera(camera, calib_dir="results"):
    """camera: serial (EDGE-001-000068) or path to a calib_fitted.json."""
    path = camera if camera.endswith(".json") else os.path.join(calib_dir, camera, "calib_fitted.json")
    if path not in _CACHE:
        _CACHE[path] = FisheyeCalib.from_json(path)
    return _CACHE[path]


def pixel_to_latlon(camera, u, v, calib_dir="results"):
    """Foot-point pixel (1920x1080 frame) -> (lat, lon), or (nan, nan) above the horizon."""
    c = load_camera(camera, calib_dir)
    E, N = c.img_to_map([u, v])[0]
    if not np.isfinite(E):
        return float("nan"), float("nan")
    lat, lon = crs_to_wgs84(E, N, c.crs or "EPSG:3006")
    return float(lat), float(lon)


def pixel_to_en(camera, u, v, calib_dir="results"):
    """-> metres east/north of the (fitted) camera, SWEREF 99 TM."""
    c = load_camera(camera, calib_dir)
    E, N = c.img_to_map([u, v])[0]
    C = c.camera_position
    return float(E - C[0]), float(N - C[1])


def read_landmarks_csv(path, crs="EPSG:3006"):
    """calib/<camera>_landmarks.csv with columns u, v, lat, lon (extra columns ignored)
    -> (pixels Nx2, map coords Nx2 in crs)."""
    rows = list(csv.DictReader(open(path)))
    px = np.array([[float(r["u"]), float(r["v"])] for r in rows])
    EN = np.array([wgs84_to_crs(float(r["lat"]), float(r["lon"]), crs) for r in rows])
    return px, EN
