"""One way to call 'pixel -> lat/lon' no matter who wrote the geometry.

--geo results            -> our fitted fisheye calibrations: results/<camera>/calib_fitted.json
--geo calib              -> same, but files named calib/<camera>.json (FisheyeCalib format)
--geo path/to/geo.py     -> any module with pixel_to_latlon(camera, u, v) -> (lat, lon)
"""
import importlib.util, os
import numpy as np


def get_mapper(spec):
    if spec.endswith(".py"):
        s = importlib.util.spec_from_file_location("team_geo", spec)
        m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
        return lambda cam, u, v: m.pixel_to_latlon(cam, float(u), float(v))
    from .flox import pixel_to_latlon, load_camera
    from .fisheye import FisheyeCalib
    if os.path.isdir(spec) and any(os.path.exists(os.path.join(spec, d, "calib_fitted.json")) for d in os.listdir(spec)):
        return lambda cam, u, v: pixel_to_latlon(cam, u, v, calib_dir=spec)
    return lambda cam, u, v: pixel_to_latlon(os.path.join(spec, f"{cam}.json"), u, v)


def fitted_camera_position(spec, cam):
    """(E, N) of the fitted camera in EPSG:3006 if a FisheyeCalib exists for it, else None."""
    from .fisheye import FisheyeCalib
    for p in (os.path.join(spec, cam, "calib_fitted.json"), os.path.join(spec, f"{cam}.json")):
        if not spec.endswith(".py") and os.path.exists(p):
            try:
                return FisheyeCalib.from_json(p).camera_position[:2]
            except Exception:
                return None
    return None
