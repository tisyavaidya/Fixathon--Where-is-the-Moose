"""Data helpers for the Streamlit app (kept separate so they can be tested without Streamlit)."""
from __future__ import annotations
import csv, json, os
import numpy as np, cv2
from .calib import GroundCalib
from .camtrap import CamtrapPackage
from .geo import crs_to_wgs84


def _json(path):
    with open(path) as f:
        return json.load(f)


def _csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class CameraResult:
    def __init__(self, folder):
        self.folder = folder
        self.cam = _json(os.path.join(folder, "camera.json"))
        self.summary = _json(os.path.join(folder, "summary.json"))
        self.calib = GroundCalib.from_json(os.path.join(folder, "calib_fitted.json"))
        p = os.path.join(folder, "animals.csv")
        self.animals = _csv(p) if os.path.getsize(p) else []
        p = os.path.join(folder, "accuracy.csv")
        self.accuracy = _csv(p) if os.path.exists(p) else []
        self.pkg = CamtrapPackage(self.cam["package"])
        p = os.path.join(folder, "paired_summary.json")
        self.paired = _json(p) if os.path.exists(p) else None
        self._by_image, self._by_burst = {}, {}            # built once: the app looks rows up on every rerun
        for r in self.animals:
            self._by_image.setdefault(r["image_id"], []).append(r)
            self._by_burst.setdefault(r["burst_id"], []).append(r)
        for rs in self._by_burst.values():
            rs.sort(key=lambda r: r["timestamp"])

    @property
    def images(self):
        return list(self._by_image)                         # insertion order = first appearance

    def rows_for(self, image_id):
        return self._by_image.get(image_id, [])

    def burst_rows(self, burst_id):
        return self._by_burst.get(burst_id, [])

    def annotated_image(self, image_id):
        path = self.pkg.image_path(image_id)
        img = cv2.imread(path) if path else None
        if img is None:
            return None
        for r in self.rows_for(image_id):
            x1, y1, x2, y2 = (int(float(r[k])) for k in ("x1", "y1", "x2", "y2"))
            ok = r["reliable"] == "True"
            col = (0, 200, 255) if ok else (140, 140, 140)
            t = max(2, img.shape[1] // 600)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, t)
            cv2.circle(img, (int(float(r["foot_u"])), int(float(r["foot_v"]))), 4 * t, (0, 0, 255), -1)
            cv2.putText(img, f"{float(r['dist_m']):.1f} m", (x1, max(y1 - 8, 20)), 0, 0.5 * t, col, t)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def to_latlon(self, E, N):
        lat, lon = crs_to_wgs84(E, N, self.cam["crs"])
        return float(lat), float(lon)

    @property
    def camera_latlon(self):
        if self.calib.R is not None:
            c = self.calib.camera_position
            return self.to_latlon(c[0], c[1])
        return self.cam["lat"], self.cam["lon"]

    def view_cone(self, reach_m=25.0):
        """Lat/lon polygon of the ground the camera sees, out to reach_m."""
        W, H = self.cam["img_size"]
        c = self.calib.camera_position[:2] if self.calib.R is not None else np.array([self.cam["camE"], self.cam["camN"]])
        return [self.to_latlon(*p) for p in [c, *self.calib.edge_footprint(c, W, H, reach_m, step=3)]]

    def accuracy_table(self):
        out = {}
        for r in self.accuracy:
            k = (r["method"], r["test"])
            if r["error_m"] not in ("nan", ""):
                out.setdefault(k, []).append(float(r["error_m"]))
        return [dict(method=m, test=t, n=len(v), median_m=round(float(np.median(v)), 2),
                     p90_m=round(float(np.percentile(v, 90)), 2)) for (m, t), v in sorted(out.items())]
