"""Camera <-> map calibration.

Level 1 (baseline, always works): ground-plane homography H from >= 4 clicked
landmark pairs (camera pixel <-> map metres). Assumes the ground in view is a
plane. No camera model needed.

Level 2 (free extra): recover the camera pose (position, height, tilt) from H
plus the intrinsics K (focal length from the phone/trail-cam FOV, or estimated
from H itself). The pose is what lets us measure animal *height* and the
camera-to-animal distance, and it gives a sanity check: the recovered camera
position should land where the camera really is on the orthophoto.
"""
from __future__ import annotations
import json
import math
import numpy as np
import cv2


def K_from_fov(width: int, height: int, hfov_deg: float) -> np.ndarray:
    f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


class GroundCalib:
    def __init__(self, H, origin, K=None, R=None, t=None, img_size=None, pairs=None):
        self.H = np.asarray(H, float)            # image px -> local map (E-E0, N-N0)
        self.origin = np.asarray(origin, float)  # (E0, N0), keeps numbers well conditioned
        self.K, self.R, self.t = K, R, t
        self.img_size = img_size
        self.pairs = pairs                        # (cam_px, map_xy) used for the fit

    # ------------------------------------------------------------ fitting
    @classmethod
    def fit(cls, cam_px, map_xy, ransac=False, ransac_thresh_m=1.5, img_size=None):
        cam_px = np.asarray(cam_px, float)
        map_xy = np.asarray(map_xy, float)
        if len(cam_px) < 4:
            raise ValueError("need >= 4 point pairs")
        origin = map_xy.mean(0)
        method = cv2.RANSAC if ransac else 0
        H, mask = cv2.findHomography(cam_px, map_xy - origin, method, ransac_thresh_m)
        if H is None:
            raise RuntimeError("homography failed (points collinear?)")
        c = cls(H, origin, img_size=img_size, pairs=(cam_px, map_xy))
        c.inliers = mask.ravel().astype(bool) if mask is not None else np.ones(len(cam_px), bool)
        return c

    @classmethod
    def fit_pnp(cls, cam_px, map_xy, K, img_size=None, ransac=False):
        """Constrained fit: known intrinsics K -> only 6 pose DOF instead of 8
        homography DOF. Much more stable with few / noisy landmarks."""
        cam_px = np.asarray(cam_px, float)
        map_xy = np.asarray(map_xy, float)
        origin = map_xy.mean(0)
        obj = np.c_[map_xy - origin, np.zeros(len(map_xy))]
        K = np.asarray(K, float)
        # init from the homography solution, then refine with Levenberg-Marquardt
        h0 = cls.fit(cam_px, map_xy, img_size=img_size).set_intrinsics(K)
        rvec0, _ = cv2.Rodrigues(h0.R)
        if ransac:
            ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, cam_px, K, None, rvec0, h0.t.reshape(3, 1).copy(),
                                                     useExtrinsicGuess=True, reprojectionError=8.0)
        else:
            ok, rvec, tvec = cv2.solvePnP(obj, cam_px, K, None, rvec0, h0.t.reshape(3, 1).copy(),
                                          useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return h0
        R, _ = cv2.Rodrigues(rvec)
        t = tvec.ravel()
        G = K @ np.c_[R[:, 0], R[:, 1], t]          # local ground -> image
        H = np.linalg.inv(G); H /= H[2, 2]
        c = cls(H, origin, K=K, R=R, t=t, img_size=img_size, pairs=(cam_px, map_xy))
        c.inliers = np.ones(len(cam_px), bool)
        return c

    @classmethod
    def fit_known_camera(cls, cam_px, map_xy, K, cam_EN, height, img_size=None,
                         yaw0_deg=None, free_position=True, fix_roll=None, iters=80):
        """Few-click calibration: camera position (map E,N) and height are KNOWN
        (from the deployment record), so only yaw, pitch, roll are fitted
        (+ E,N offset if free_position). 2 landmarks = 4 equations >= 3 unknowns."""
        cam_px = np.asarray(cam_px, float); map_xy = np.asarray(map_xy, float)
        K = np.asarray(K, float); origin = np.asarray(cam_EN, float)
        G = map_xy - origin
        if yaw0_deg is None:
            yaw0_deg = math.degrees(math.atan2(G[:, 0].mean(), G[:, 1].mean()))
        if fix_roll is None:                       # 2 landmarks + free position: 4 eqs -> fix roll = 0
            fix_roll = free_position and len(cam_px) < 3
        # params: yaw, pitch, [roll], [dE, dN]
        p = np.array([math.radians(yaw0_deg), math.radians(5.0)] + ([] if fix_roll else [0.0])
                     + ([0.0, 0.0] if free_position else []))
        nr = 2 if fix_roll else 3

        def pose(p):
            yaw, pit = p[:2]
            rol = 0.0 if fix_roll else p[2]
            fwd = np.array([math.sin(yaw) * math.cos(pit), math.cos(yaw) * math.cos(pit), -math.sin(pit)])
            rgt = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
            dwn = np.cross(fwd, rgt)
            r2 = math.cos(rol) * rgt + math.sin(rol) * dwn
            d2 = -math.sin(rol) * rgt + math.cos(rol) * dwn
            R = np.vstack([r2, d2, fwd])
            C = np.array([p[nr] if free_position else 0.0, p[nr + 1] if free_position else 0.0, height])
            return R, -R @ C

        def resid(p):
            R, t = pose(p)
            X = np.c_[G, np.zeros(len(G))] @ R.T + t
            uv = X @ K.T
            return ((uv[:, :2] / uv[:, 2:3]) - cam_px).ravel()

        lam = 1e-2
        for _ in range(iters):                       # Levenberg-Marquardt, numeric Jacobian
            r = resid(p)
            J = np.empty((len(r), len(p)))
            for k in range(len(p)):
                e = np.zeros(len(p)); e[k] = 1e-6 if k < nr else 1e-4
                J[:, k] = (resid(p + e) - r) / e[k]
            A = J.T @ J
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -J.T @ r)
            if np.sum(resid(p + step) ** 2) < np.sum(r ** 2):
                p, lam = p + step, lam * 0.3
                if np.linalg.norm(step) < 1e-9:
                    break
            else:
                lam *= 10
        R, t = pose(p)
        dEN = p[nr:nr + 2] if free_position else np.zeros(2)
        Gm = K @ np.c_[R[:, 0], R[:, 1], t]
        H = np.linalg.inv(Gm); H /= H[2, 2]
        c = cls(H, origin, K=K, R=R, t=t, img_size=img_size, pairs=(cam_px, map_xy))
        c.inliers = np.ones(len(cam_px), bool)
        c.fit_info = dict(yaw_deg=math.degrees(p[0]) % 360, pitch_deg=math.degrees(p[1]),
                          roll_deg=0.0 if fix_roll else math.degrees(p[2]),
                          camera_shift_m=[float(dEN[0]), float(dEN[1])], rms_px=float(np.sqrt(np.mean(resid(p) ** 2))))
        return c

    # --------------------------------------------------------- projection
    def img_to_map(self, uv) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, float))
        p = np.c_[uv, np.ones(len(uv))] @ self.H.T
        return p[:, :2] / p[:, 2:3] + self.origin

    def map_to_img(self, xy) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, float)) - self.origin
        p = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(self.H).T
        return p[:, :2] / p[:, 2:3]

    def is_below_horizon(self, uv) -> np.ndarray:
        """Pixels above the horizon map 'behind' the camera -> invalid."""
        uv = np.atleast_2d(np.asarray(uv, float))
        w = (np.c_[uv, np.ones(len(uv))] @ self.H.T)[:, 2]
        if getattr(self, "_valid_sign", None) is None:
            # sign of w for the calibration points defines the valid side (H and pairs never change)
            w0 = (np.c_[self.pairs[0], np.ones(len(self.pairs[0]))] @ self.H.T)[:, 2]
            self._valid_sign = np.sign(np.median(w0))
        return np.sign(w) == self._valid_sign

    def edge_footprint(self, cam_xy, width, height, reach_m, step=3):
        """Map points (E, N) where the left and right image edges stop seeing ground: walking up
        each edge from the bottom row, the last pixel that is below the horizon and within
        reach_m of cam_xy. Up to two points (an edge with no valid pixel is left out)."""
        vs = np.arange(height - 1, 0, -step)
        out = []
        for u in (0, width - 1):
            uv = np.c_[np.full(len(vs), u, float), vs]
            EN = self.img_to_map(uv)
            good = self.is_below_horizon(uv) & (np.hypot(EN[:, 0] - cam_xy[0], EN[:, 1] - cam_xy[1]) <= reach_m)
            stop = len(good) if good.all() else int(np.argmin(good))     # first pixel that fails
            if stop > 0:
                out.append(tuple(EN[stop - 1]))
        return out

    def reprojection_errors(self) -> np.ndarray:
        cam, mp = self.pairs
        return np.linalg.norm(self.img_to_map(cam) - mp, axis=1)

    def loo_errors(self) -> np.ndarray:
        """Leave-one-out map error (m) per landmark: honest calibration check."""
        cam, mp = self.pairs
        out = []
        for i in range(len(cam)):
            m = np.arange(len(cam)) != i
            if m.sum() < 4:
                return np.array([])
            c = (GroundCalib.fit_pnp(cam[m], mp[m], self.K, self.img_size) if self.K is not None
                 else GroundCalib.fit(cam[m], mp[m]))
            out.append(np.linalg.norm(c.img_to_map(cam[i])[0] - mp[i]))
        return np.array(out)

    # ------------------------------------------------------------ pose
    def estimate_focal(self) -> float | None:
        """Focal length (px) from H alone, assuming square pixels, centred
        principal point. Unstable if the camera looks straight down or almost
        horizontally; prefer a known FOV."""
        w, h = self.img_size
        T = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])
        G = T @ np.linalg.inv(self.H)          # local ground -> centred image
        g1, g2 = G[:, 0], G[:, 1]
        cands = []
        den = g1[2] * g2[2]
        if abs(den) > 1e-12:
            cands.append(-(g1[0] * g2[0] + g1[1] * g2[1]) / den)
        den = g2[2] ** 2 - g1[2] ** 2
        if abs(den) > 1e-12:
            cands.append((g1[0] ** 2 + g1[1] ** 2 - g2[0] ** 2 - g2[1] ** 2) / den)
        cands = [c for c in cands if c > 0]
        return float(math.sqrt(np.mean(cands))) if cands else None

    def set_intrinsics(self, K):
        """Recover R, t (ground frame: x=E, y=N, z=up, origin=self.origin)."""
        self.K = np.asarray(K, float)
        G = np.linalg.inv(self.K) @ np.linalg.inv(self.H)
        lam = 2.0 / (np.linalg.norm(G[:, 0]) + np.linalg.norm(G[:, 1]))
        if G[2, 2] * lam < 0:          # ground origin must be in front of camera
            lam = -lam
        r1, r2, t = lam * G[:, 0], lam * G[:, 1], lam * G[:, 2]
        R = np.c_[r1, r2, np.cross(r1, r2)]
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            R = U @ np.diag([1, 1, -1]) @ Vt
        self.R, self.t = R, t
        return self

    @property
    def camera_center_local(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def camera_position(self):
        """(E, N, height above ground plane) in metres."""
        c = self.camera_center_local
        return np.array([c[0] + self.origin[0], c[1] + self.origin[1], c[2]])

    def pixel_ray(self, uv):
        """Ray (origin, unit dir) in local ground frame."""
        d = self.R.T @ np.linalg.inv(self.K) @ np.array([uv[0], uv[1], 1.0])
        return self.camera_center_local, d / np.linalg.norm(d)

    # -------------------------------------------------------------- io
    def to_json(self, path):
        d = dict(H=self.H.tolist(), origin=self.origin.tolist(), img_size=self.img_size,
                 K=None if self.K is None else self.K.tolist(),
                 pairs=None if self.pairs is None else [self.pairs[0].tolist(), self.pairs[1].tolist()])
        json.dump(d, open(path, "w"), indent=1)

    @classmethod
    def from_json(cls, path):
        d = json.load(open(path))
        pairs = None if d["pairs"] is None else (np.array(d["pairs"][0]), np.array(d["pairs"][1]))
        c = cls(np.array(d["H"]), np.array(d["origin"]), img_size=d["img_size"], pairs=pairs)
        if d.get("K") is not None:
            c.set_intrinsics(np.array(d["K"]))
        return c
