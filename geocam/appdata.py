"""Data helpers for the Streamlit app (kept separate so they can be tested without Streamlit)."""
from __future__ import annotations
import csv, json, math, os
import numpy as np, cv2
from .calib import GroundCalib
from .camtrap import CamtrapPackage
from .geo import crs_to_wgs84


class CameraResult:
    def __init__(self, folder):
        self.folder = folder
        self.cam = json.load(open(os.path.join(folder, "camera.json")))
        self.summary = json.load(open(os.path.join(folder, "summary.json")))
        self.is_flox = self.cam.get("type") == "flox"
        if self.is_flox:
            from .fisheye import FisheyeCalib
            self.calib = FisheyeCalib.from_json(os.path.join(folder, "calib_fitted.json"))
        else:
            self.calib = GroundCalib.from_json(os.path.join(folder, "calib_fitted.json"))
        p = os.path.join(folder, "animals.csv")
        self.animals = list(csv.DictReader(open(p))) if os.path.getsize(p) else []
        p = os.path.join(folder, "accuracy.csv")
        self.accuracy = list(csv.DictReader(open(p))) if os.path.exists(p) else []
        self.pkg = None if self.is_flox else CamtrapPackage(self.cam["package"])
        p = os.path.join(folder, "paired_summary.json")
        self.paired = json.load(open(p)) if os.path.exists(p) else None

    @property
    def images(self):
        seen, out = set(), []
        for r in self.animals:
            if r["image_id"] not in seen:
                seen.add(r["image_id"]); out.append(r["image_id"])
        return out

    def rows_for(self, image_id):
        return [r for r in self.animals if r["image_id"] == image_id]

    def burst_rows(self, burst_id):
        return sorted((r for r in self.animals if r["burst_id"] == burst_id), key=lambda r: r["timestamp"])

    def _read_image(self, image_id):
        if not self.is_flox:
            return cv2.imread(self.pkg.image_path(image_id))
        r = self.rows_for(image_id)[0]
        cap = cv2.VideoCapture(os.path.join(self.cam["data"], r["video"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r["frame_index"])); ok, img = cap.read()
        return img

    def annotated_image(self, image_id):
        img = self._read_image(image_id)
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
        pts = [self.to_latlon(*c)]
        for u in (0, W - 1):
            far = None
            for v in range(H - 1, 0, -3):
                if not self.calib.is_below_horizon([u, v])[0]:
                    break
                E, N = self.calib.img_to_map([u, v])[0]
                if math.hypot(E - c[0], N - c[1]) > reach_m:
                    break
                far = (E, N)
            if far:
                pts.append(self.to_latlon(*far))
        return pts

    def accuracy_table(self):
        out = {}
        for r in self.accuracy:
            k = (r["method"], r["test"])
            if r["error_m"] not in ("nan", ""):
                out.setdefault(k, []).append(float(r["error_m"]))
        return [dict(method=m, test=t, n=len(v), median_m=round(float(np.median(v)), 2),
                     p90_m=round(float(np.percentile(v, 90)), 2)) for (m, t), v in sorted(out.items())]
