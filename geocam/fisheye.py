"""Fisheye ground-plane camera for the Flox edge cameras.

Lens model: equidistant fisheye  r = f * theta * (1 + k1 * theta^2)
  (theta = angle between the pixel's ray and the optical axis, r = pixel distance from
   the principal point). Principal point defaults to the image centre.
Pose: heading (yaw, compass deg), pitch (down positive), roll, height above ground and a
  small shift of the camera from its recorded GPS position.

Unknowns per camera: f, (k1), yaw, pitch, roll, height, dE, dN. They are fitted from
clicked ground landmarks (camera pixel <-> map metres), with soft priors from the Flox
metadata (heading +-10 deg, position +- a few metres) so 5-8 landmarks are enough.
The class mirrors GroundCalib's interface (img_to_map, is_below_horizon, pixel_ray,
camera_position, origin, R, to_json/from_json), so measure.py and the app work unchanged.
"""
from __future__ import annotations
import json, math
import numpy as np


def _R(yaw, pitch, roll):
    fwd = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), -math.sin(pitch)])
    rgt = np.array([math.cos(yaw), -math.sin(yaw), 0.0])
    dwn = np.cross(fwd, rgt)
    r2 = math.cos(roll) * rgt + math.sin(roll) * dwn
    d2 = -math.sin(roll) * rgt + math.cos(roll) * dwn
    return np.vstack([r2, d2, fwd])          # world (E, N, up) -> camera (right, down, forward)


class FisheyeCalib:
    PARAMS = ["yaw", "pitch", "roll", "height", "dE", "dN", "logf", "k1"]

    def __init__(self, f, k1, yaw_deg, pitch_deg, roll_deg, height, dE, dN, origin,
                 img_size, cx=None, cy=None, pairs=None, crs=None, info=None):
        self.f, self.k1 = float(f), float(k1)
        self.yaw_deg, self.pitch_deg, self.roll_deg = float(yaw_deg), float(pitch_deg), float(roll_deg)
        self.height, self.dE, self.dN = float(height), float(dE), float(dN)
        self.origin = np.asarray(origin, float)
        self.img_size = list(img_size)
        self.cx = float(img_size[0] / 2 if cx is None else cx)
        self.cy = float(img_size[1] / 2 if cy is None else cy)
        self.pairs = pairs
        self.crs = crs
        self.info = info or {}
        self.R = _R(math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg))
        self.C = np.array([dE, dN, height])     # camera centre, local frame (origin = recorded position)
        self.K = None                           # (no pinhole K: fisheye)

    # ------------------------------------------------------------ lens
    def _r_of_theta(self, th):
        return self.f * th * (1 + self.k1 * th ** 2)

    def _theta_of_r(self, r):
        th = r / self.f
        for _ in range(20):                      # Newton
            g = self._r_of_theta(th) - r
            dg = self.f * (1 + 3 * self.k1 * th ** 2)
            th = th - g / dg
        return th

    def project_local(self, X):
        """local points (E-E0, N-N0, z) -> pixels (N,2), plus angle from axis."""
        Xc = (np.atleast_2d(X) - self.C) @ self.R.T
        rho = np.hypot(Xc[:, 0], Xc[:, 1])
        th = np.arctan2(rho, Xc[:, 2])
        r = self._r_of_theta(th)
        s = np.where(rho > 1e-12, r / np.maximum(rho, 1e-12), 0.0)
        return np.c_[self.cx + s * Xc[:, 0], self.cy + s * Xc[:, 1]], th

    def project_map(self, EN, z=0.0):
        EN = np.atleast_2d(EN) - self.origin
        return self.project_local(np.c_[EN, np.full(len(EN), z)])[0]

    def pixel_ray(self, uv):
        du, dv = uv[0] - self.cx, uv[1] - self.cy
        r = math.hypot(du, dv)
        th = self._theta_of_r(r)
        if r < 1e-9:
            dc = np.array([0, 0, 1.0])
        else:
            dc = np.array([math.sin(th) * du / r, math.sin(th) * dv / r, math.cos(th)])
        d = self.R.T @ dc
        return self.C.copy(), d / np.linalg.norm(d)

    # ------------------------------------------------------------ ground
    def img_to_map(self, uv):
        uv = np.atleast_2d(np.asarray(uv, float))
        out = np.full((len(uv), 2), np.nan)
        for i, p in enumerate(uv):
            C, d = self.pixel_ray(p)
            if d[2] < -1e-6:
                s = -C[2] / d[2]
                out[i] = C[:2] + s * d[:2] + self.origin
        return out

    def is_below_horizon(self, uv):
        uv = np.atleast_2d(np.asarray(uv, float))
        return np.array([self.pixel_ray(p)[1][2] < -1e-3 for p in uv])

    @property
    def camera_position(self):
        return np.array([self.origin[0] + self.dE, self.origin[1] + self.dN, self.height])

    # ------------------------------------------------------------ fit
    @classmethod
    def fit(cls, cam_px, map_xy, img_size, cam_EN, heading_deg, crs=None,
            heading_sigma_deg=10.0, pos_sigma_m=5.0, height_prior=(1.0, 1.5),
            fit_k1=None, click_sigma_px=3.0):
        cam_px = np.asarray(cam_px, float); map_xy = np.asarray(map_xy, float)
        G = map_xy - np.asarray(cam_EN, float)
        n = len(cam_px)
        fit_k1 = (n >= 8) if fit_k1 is None else fit_k1
        W, H = img_size
        idx = list(range(7)) + ([7] if fit_k1 else [])

        def build(p):
            full = np.array([math.radians(heading_deg), math.radians(5), 0, 1.0, 0, 0, math.log(W / math.pi), 0.0])
            full[idx] = p
            return full

        def make(full):
            yaw, pit, rol, h, dE, dN, lf, k1 = full
            return cls(math.exp(lf), k1, math.degrees(yaw), math.degrees(pit), math.degrees(rol), h, dE, dN,
                       cam_EN, img_size, crs=crs)

        def resid(p):
            full = build(p)
            c = make(full)
            Xl = np.c_[G, np.zeros(n)]
            uv, th = c.project_local(Xl)
            behind = (Xl - c.C) @ c.R.T
            rpx = (uv - cam_px).ravel() / click_sigma_px
            rpx = np.where(np.repeat(behind[:, 2] > -0.5 * np.linalg.norm(behind, axis=1), 2), rpx, 50.0)
            dyaw = (math.degrees(full[0]) - heading_deg + 180) % 360 - 180
            pri = [dyaw / heading_sigma_deg, full[4] / pos_sigma_m, full[5] / pos_sigma_m,
                   (full[3] - height_prior[0]) / height_prior[1], full[2] / math.radians(15),
                   (full[6] - math.log(W / math.pi)) / 0.7]
            if fit_k1:
                pri.append(full[7] / 0.1)
            return np.r_[rpx, pri]

        best = None
        for f0 in (W / math.pi * 0.7, W / math.pi, W / math.pi * 1.4):
            for pit0 in (2.0, 10.0, 25.0):
                for h0 in (0.6, 1.5):
                    p = build(np.zeros(len(idx)))
                    p[1], p[3], p[6] = math.radians(pit0), h0, math.log(f0)
                    p = p[idx]
                    lam = 1e-2
                    for _ in range(100):
                        r = resid(p)
                        J = np.empty((len(r), len(p)))
                        for k in range(len(p)):
                            e = np.zeros(len(p)); e[k] = 1e-6
                            J[:, k] = (resid(p + e) - r) / 1e-6
                        A = J.T @ J
                        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -J.T @ r)
                        rn = resid(p + step)
                        if rn @ rn < r @ r:
                            p, lam = p + step, lam * 0.3
                            if np.linalg.norm(step) < 1e-8:
                                break
                        else:
                            lam *= 10
                            if lam > 1e8:
                                break
                    cost = float(resid(p) @ resid(p))
                    if best is None or cost < best[0]:
                        best = (cost, p)
        full = build(best[1])
        c = make(full)
        c.pairs = (cam_px, map_xy)
        uv, _ = c.project_local(np.c_[G, np.zeros(n)])
        c.info = dict(rms_px=float(np.sqrt(np.mean(np.sum((uv - cam_px) ** 2, 1)))), n_landmarks=n, fit_k1=bool(fit_k1),
                      heading_record_deg=heading_deg, heading_fit_deg=c.yaw_deg % 360,
                      camera_shift_m=[c.dE, c.dN], height_m=c.height, pitch_deg=c.pitch_deg,
                      roll_deg=c.roll_deg, f_px=c.f, k1=c.k1)
        return c

    def loo_errors(self, **kw):
        cam, mp = self.pairs
        out = []
        for i in range(len(cam)):
            m = np.arange(len(cam)) != i
            c = FisheyeCalib.fit(cam[m], mp[m], self.img_size, self.origin, self.info.get("heading_record_deg", self.yaw_deg),
                                 crs=self.crs, **kw)
            out.append(float(np.linalg.norm(c.img_to_map(cam[i])[0] - mp[i])))
        return np.array(out)

    # ------------------------------------------------------------ io
    def to_json(self, path):
        d = dict(type="fisheye", f=self.f, k1=self.k1, yaw_deg=self.yaw_deg, pitch_deg=self.pitch_deg,
                 roll_deg=self.roll_deg, height=self.height, dE=self.dE, dN=self.dN, origin=self.origin.tolist(),
                 img_size=self.img_size, cx=self.cx, cy=self.cy, crs=self.crs, info=self.info,
                 pairs=None if self.pairs is None else [np.asarray(self.pairs[0]).tolist(), np.asarray(self.pairs[1]).tolist()])
        json.dump(d, open(path, "w"), indent=1)

    @classmethod
    def from_json(cls, path):
        d = json.load(open(path))
        pairs = None if d.get("pairs") is None else (np.array(d["pairs"][0]), np.array(d["pairs"][1]))
        return cls(d["f"], d["k1"], d["yaw_deg"], d["pitch_deg"], d["roll_deg"], d["height"], d["dE"], d["dN"],
                   d["origin"], d["img_size"], d.get("cx"), d.get("cy"), pairs, d.get("crs"), d.get("info"))
