"""Call the geometry team's pixel_to_latlon, whatever file it lives in.

--geo path/to/geo.py must define   pixel_to_latlon(camera, u, v) -> (lat, lon)   (nan, nan above the horizon)
and may define                     camera_latlon(camera) -> (lat, lon)   (the fitted camera position).
Without camera_latlon the recorded position from cameras.json is used.
"""
import importlib.util, json, os


def load_geo(path):
    spec = importlib.util.spec_from_file_location("team_geo", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def get_mapper(path):
    m = load_geo(path)
    return lambda cam, u, v: m.pixel_to_latlon(cam, float(u), float(v))


def camera_positions(path, data_dir):
    """camera -> (lat, lon): fitted position if geo.py offers camera_latlon, else the recorded one."""
    m = load_geo(path)
    cams = {c["device_serial"]: c for c in json.load(open(os.path.join(data_dir, "cameras.json")))}
    out = {}
    for cam, c in cams.items():
        try:
            out[cam] = tuple(m.camera_latlon(cam))
        except Exception:
            out[cam] = (c["camera_lat"], c["camera_lon"])
    return out
