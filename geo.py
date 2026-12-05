"""Pixel -> map for the Flox cameras. The one file the rest of the team calls.

    from geo import pixel_to_latlon
    lat, lon = pixel_to_latlon("EDGE-001-000068", u, v)     # nan, nan at/above the horizon

Pixels are in the 1920x1080 frame (u = x * 1920, v = y * 1080 from the Flox box fractions);
the foot point is the bottom-centre of the box. Ground coordinates are metres east/north of
the (fitted) camera, SWEREF 99 TM (EPSG:3006) axes. Works on scalars or numpy arrays.

Reads calib/lens.json and calib/<camera>.json (re-read automatically when they change). A
camera without a calib file falls back to its recorded position/heading with height 2 m and
tilt 10 deg: is_fitted(camera) says which you got.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from geometry.io import load_camera, load_lens  # noqa: E402

CALIB = os.environ.get("GEO_CALIB_DIR", os.path.join(_ROOT, "calib"))
_cache = {}


def _stamp(camera):
    out = []
    for p in (os.path.join(CALIB, "lens.json"), os.path.join(CALIB, f"{camera}.json")):
        out.append(os.path.getmtime(p) if os.path.exists(p) else 0)
    return tuple(out)


def get_camera(camera):
    """The geometry.camera.Camera object (fitted if calib/<camera>.json exists)."""
    st = _stamp(camera)
    hit = _cache.get(camera)
    if hit is None or hit[0] != st:
        cam = load_camera(camera, CALIB, load_lens(CALIB))
        _cache[camera] = (st, cam)
    return _cache[camera][1]


def _out(x):
    x = np.asarray(x, float)
    return float(x) if x.ndim == 0 else x


def _mask_outside(cam, u, v, *arrs):
    bad = ~cam.lens.inside(u, v)
    return tuple(np.where(bad, np.nan, a) for a in arrs)


# --------------------------------------------------------------------------- main API
def pixel_to_latlon(camera, u, v):
    """(lat, lon) of the ground point seen at pixel (u, v); nan above the horizon or outside the lens circle."""
    cam = get_camera(camera)
    lat, lon = cam.pixel_to_latlon(u, v)
    lat, lon = _mask_outside(cam, u, v, lat, lon)
    return _out(lat), _out(lon)


def camera_latlon(camera):
    """Fitted camera position (lat, lon)."""
    return get_camera(camera).camera_latlon()


def pixel_to_ground(camera, u, v):
    """(east_m, north_m) of the ground point relative to the camera."""
    cam = get_camera(camera)
    e, n = cam.pixel_to_offset(u, v)
    e, n = _mask_outside(cam, u, v, e, n)
    return _out(e), _out(n)


def distance_m(camera, u, v):
    e, n = pixel_to_ground(camera, u, v)
    return _out(np.hypot(e, n))


def bearing_deg(camera, u, v):
    """Compass bearing from the camera to the ground point (0 = north, clockwise)."""
    e, n = pixel_to_ground(camera, u, v)
    return _out(np.degrees(np.arctan2(e, n)) % 360)


def latlon_to_pixel(camera, lat, lon, z=0.0):
    """Where a map point (z metres above ground) appears in the frame."""
    u, v = get_camera(camera).latlon_to_pixel(lat, lon, z)
    return _out(u), _out(v)


def ground_to_pixel(camera, east_m, north_m, z=0.0):
    cam = get_camera(camera)
    u, v = cam.local_to_pixel(cam.de + np.asarray(east_m, float), cam.dn + np.asarray(north_m, float), z)
    return _out(u), _out(v)


def animal_height_m(camera, u, v_top, v_foot):
    """Height (m) implied by a box: foot gives the distance, the top the height."""
    from geometry.fit import deer_height_estimates
    b = np.stack(np.broadcast_arrays(np.asarray(u, float), np.asarray(v_top, float), np.asarray(v_foot, float)), -1)
    H, _ = deer_height_estimates(get_camera(camera), b.reshape(-1, 3))
    return _out(H.reshape(b.shape[:-1]))


def horizon_pixels(camera):
    """(u, v) arrays of the true horizon line in the frame."""
    return get_camera(camera).horizon_pixels()


def is_fitted(camera):
    return bool(get_camera(camera).meta.get("fitted"))


def camera_pose(camera):
    """Pose and calibration info: height_m, tilt_deg, roll_deg, heading_deg, position shift, lens f,
    method, 1-sigma uncertainties where known, and whether it was fitted at all."""
    cam = get_camera(camera)
    lat, lon = cam.camera_latlon()
    return dict(camera=camera, fitted=is_fitted(camera), method=cam.meta.get("method", "prior"),
                height_m=cam.height, tilt_deg=cam.tilt, roll_deg=cam.roll, heading_deg=cam.heading,
                heading_recorded_deg=cam.heading0, shift_m=math.hypot(cam.de, cam.dn), lat=lat, lon=lon,
                f_px=cam.lens.f, image_circle=(cam.lens.cx, cam.lens.cy, cam.lens.R),
                pose_std=cam.meta.get("pose_std", {}), ground_slope_deg=cam.meta.get("ground_slope_deg"))


if __name__ == "__main__":
    for c in ("EDGE-001-000068", "EDGE-001-000013", "EDGE-001-000067"):
        p = camera_pose(c)
        print(c, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in p.items() if k not in ("camera",)})
        for v in (600, 700, 800, 1000):
            d = distance_m(c, 960, v)
            print(f"   pixel (960, {v}) -> {d:6.1f} m")
