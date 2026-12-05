"""Reading the Flox folder and the team's calibration files."""
from __future__ import annotations

import csv
import json
import os

import numpy as np

from .camera import Camera
from .lens import H, W, Lens

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "flox_challenge_a_pixel_to_gps")
CALIB = os.path.join(ROOT, "calib")
RESULTS = os.path.join(ROOT, "results")

# fallback if cameras.json is not around (values from the Flox README)
RECORDED = {
    "EDGE-001-000068": (59.412076, 17.466778, 90.0),
    "EDGE-001-000013": (59.406689, 17.467525, 174.0),
    "EDGE-001-000067": (59.407008, 17.467650, 178.0),
}


def recorded_cameras(data_dir=DATA):
    p = os.path.join(data_dir, "cameras.json")
    if os.path.exists(p):
        with open(p) as fh:
            return {c["device_serial"]: (c["camera_lat"], c["camera_lon"], float(c["camera_heading_deg"]))
                    for c in json.load(fh)}
    return dict(RECORDED)


def load_lens(calib_dir=CALIB):
    p = os.path.join(calib_dir, "lens.json")
    return Lens.load(p) if os.path.exists(p) else Lens()


def prior_camera(name, lens=None, data_dir=DATA, **pose):
    lat, lon, hdg = recorded_cameras(data_dir)[name]
    return Camera(name, lat, lon, hdg, lens or Lens(), **pose)


def load_camera(name, calib_dir=CALIB, lens=None, data_dir=DATA):
    """Fitted camera from calib/<name>.json, else the recorded prior (meta['fitted'] = False)."""
    lens = lens or load_lens(calib_dir)
    p = os.path.join(calib_dir, f"{name}.json")
    if os.path.exists(p):
        cam = Camera.load(p, lens)
        cam.meta.setdefault("fitted", True)
        return cam
    cam = prior_camera(name, lens, data_dir)
    cam.meta["fitted"] = False
    return cam


def read_landmarks(path):
    """calib/<camera>_landmarks.csv: name,u,v,lat,lon[,kind][,z]. Rows starting with # are skipped."""
    rows = []
    with open(path) as fh:
        for r in csv.DictReader(l for l in fh if not l.lstrip().startswith("#")):
            if not r.get("u") or not r.get("lat"):
                continue
            rows.append({k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()})
    return rows


def read_lines(path, camera=None):
    with open(path) as fh:
        d = json.load(fh)
    lines = d["lines"] if isinstance(d, dict) else d
    return [l for l in lines if camera is None or l["camera"] == camera]


def events(data_dir=DATA):
    with open(os.path.join(data_dir, "events.jsonl")) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def deer_boxes(camera, data_dir=DATA, min_score=0.5, min_h_px=6, lens=None, day_only=True):
    """All edge-model boxes of a camera as rows (event_id, frame_index, u_centre, v_top, v_foot, score).

    Drops low scores, tiny boxes and boxes whose foot is outside the usable picture circle.
    Night clips (IR) are skipped by default: their boxes include glare."""
    lens = lens or Lens()
    out = []
    for e in events(data_dir):
        if e["device_serial"] != camera:
            continue
        with open(os.path.join(data_dir, e["detections"])) as fh:
            det = json.load(fh)
        if day_only and _is_night(e):
            continue
        for fr in det.get("frames", []):
            x, y, w, h = fr["bbox"]
            if fr.get("score", 1) < min_score or h * H < min_h_px:
                continue
            uc, vt, vf = (x + w / 2) * W, y * H, (y + h) * H
            if not lens.inside(uc, vf, margin=10):
                continue
            out.append((e["event_id"], int(fr["frame_index"]), uc, vt, vf, float(fr.get("score", 1))))
    return out


def _is_night(e):
    """Local clock hour outside 07-16 in November/December at 59 N = dark (IR clip)."""
    t = e.get("event_time_local", "")
    try:
        hour = int(t[11:13])
    except ValueError:
        return False
    return hour < 7 or hour >= 16


def background_frame(camera, data_dir=DATA, step=6, max_frames=80):
    """Per-pixel median over the camera's day clips: a clean frame without animals (BGR)."""
    import cv2
    stack = []
    for e in events(data_dir):
        if e["device_serial"] != camera or _is_night(e):
            continue
        cap = cv2.VideoCapture(os.path.join(data_dir, e["video"]))
        for fi in range(0, 60, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, f = cap.read()
            if ok and cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 1].mean() > 12:
                stack.append(f)
    if not stack:
        raise RuntimeError(f"no day frames for {camera}")
    return np.median(np.stack(stack[:max_frames]), axis=0).astype(np.uint8)
