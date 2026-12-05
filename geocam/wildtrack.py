"""WILDTRACK loader (EPFL/ETH, 7 static cameras, ground-plane person positions).

Expected layout (the "Wildtrack_dataset_full.zip" / annotated release):
    Wildtrack/
      Image_subsets/C1..C7/00000000.png, 00000005.png, ...
      annotations_positions/00000000.json, ...
      calibrations/intrinsic_zero/intr_CVLab1.xml ...   (OpenCV FileStorage, camera_matrix)
      calibrations/extrinsic/extr_CVLab1.xml ...        (<rvec>, <tvec>, world units = cm)

Ground grid convention (as used by the dataset tools / MVDet):
    positionID -> grid (ix = id % 480, iy = id // 480), 2.5 cm cells,
    X = -3.0 + 0.025*ix,  Y = -9.0 + 0.025*iy   (metres)
`sanity_check()` verifies this against the boxes; if it reports large pixel
errors, the convention differs in your copy - check the dataset README.

All outputs use a "map frame" (metres, z up, right-handed): (X, s*Y) with
s = +-1 chosen so the cameras are above the ground.
"""
from __future__ import annotations
import glob, json, math, os
import xml.etree.ElementTree as ET
import numpy as np
import cv2

CAMS = ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"]
GRID_W, CELL, X0, Y0 = 480, 0.025, -3.0, -9.0


def pos_to_xy(pid: int):
    return X0 + CELL * (pid % GRID_W), Y0 + CELL * (pid // GRID_W)


def _read_vec(node):
    return np.array(node.text.split(), float)


class WTCamera:
    def __init__(self, root: str, cam: int):
        name = CAMS[cam - 1]
        fs = cv2.FileStorage(os.path.join(root, "calibrations", "intrinsic_zero", f"intr_{name}.xml"),
                             cv2.FILE_STORAGE_READ)
        self.K = fs.getNode("camera_matrix").mat()
        fs.release()
        x = ET.parse(os.path.join(root, "calibrations", "extrinsic", f"extr_{name}.xml")).getroot()
        rvec, tvec = _read_vec(x.find("rvec")), _read_vec(x.find("tvec"))
        self.R = cv2.Rodrigues(rvec)[0]
        self.t = tvec / 100.0                       # cm -> m
        C = -self.R.T @ self.t
        self.s = 1.0 if C[2] > 0 else -1.0          # flip Y,Z (a rotation) if dataset Z points down
        self.cam = cam

    # world (dataset) <-> map frame
    def map_to_world(self, xy):
        xy = np.atleast_2d(xy)
        return np.c_[xy[:, 0], self.s * xy[:, 1], np.zeros(len(xy))]

    def world_to_map(self, X):
        X = np.atleast_2d(X)
        return np.c_[X[:, 0], self.s * X[:, 1]]

    def project_map(self, xy, z=0.0):
        """map-frame ground points (+ height z above ground) -> pixels, depth."""
        W = self.map_to_world(xy)
        W[:, 2] = self.s * z
        Xc = W @ self.R.T + self.t
        uv = Xc @ self.K.T
        return uv[:, :2] / uv[:, 2:3], Xc[:, 2]

    def pixel_to_map(self, uv):
        """Exact ground homography from the dataset calibration (reference only)."""
        G = self.K @ np.c_[self.R[:, 0], self.R[:, 1], self.t]       # world (X,Y,0) -> image
        uv = np.atleast_2d(uv)
        p = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(G).T
        XY = p[:, :2] / p[:, 2:3]
        return np.c_[XY[:, 0], self.s * XY[:, 1]]

    @property
    def center_map(self):
        C = -self.R.T @ self.t
        return np.array([C[0], self.s * C[1], self.s * C[2]])      # E, N, height

    @property
    def heading_map_deg(self):
        d = self.R.T @ np.array([0, 0, 1.0])
        return math.degrees(math.atan2(d[0], self.s * d[1])) % 360

    def hfov_deg(self, width):
        return math.degrees(2 * math.atan(width / 2 / self.K[0, 0]))


def load_annotations(root: str):
    """-> dict frame_id -> list of (personID, positionID, views{viewNum: (x1,y1,x2,y2)})"""
    out = {}
    for f in sorted(glob.glob(os.path.join(root, "annotations_positions", "*.json"))):
        fid = int(os.path.splitext(os.path.basename(f))[0])
        rows = []
        for p in json.load(open(f)):
            views = {}
            for v in p["views"]:
                b = (v["xmin"], v["ymin"], v["xmax"], v["ymax"])
                if min(b) >= 0 and b[2] > b[0] and b[3] > b[1]:
                    views[int(v["viewNum"])] = tuple(float(x) for x in b)
            rows.append((int(p["personID"]), int(p["positionID"]), views))
        out[fid] = rows
    return out


def frame_path(root, cam, fid):
    return os.path.join(root, "Image_subsets", f"C{cam}", f"{fid:08d}.png")


def sanity_check(cam: WTCamera, ann, max_n=500):
    """Median pixel distance between projected GT ground point and bbox bottom-centre."""
    d = []
    for fid, rows in ann.items():
        for _, pid, views in rows:
            b = views.get(cam.cam - 1)
            if b is None:
                continue
            uv, z = cam.project_map(cam.world_to_map([[*pos_to_xy(pid), 0]]))
            if z[0] > 0:
                d.append(np.hypot(uv[0, 0] - (b[0] + b[2]) / 2, uv[0, 1] - b[3]))
            if len(d) >= max_n:
                return float(np.median(d))
    return float(np.median(d)) if d else float("nan")
