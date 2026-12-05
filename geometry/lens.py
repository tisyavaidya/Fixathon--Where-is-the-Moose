"""Fisheye lens model shared by all three Flox cameras (Flox: same camera and lens everywhere).

Model: equidistant fisheye with one extra odd term,

    r = f * (theta + k1 * theta**3)

where r is the distance in pixels from the lens centre (cx, cy) and theta the angle between the
viewing ray and the optical axis. k1 = 0 is the pure equidistant lens. Flox says the frame is
cropped with the lens centred, so (cx, cy) = (960, 540) by default.

Camera frame (OpenCV convention): x to the right, y down, z forward along the optical axis.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np

W, H = 1920, 1080


@dataclass
class Lens:
    f: float = 1000.0          # pixels per radian at the centre
    k1: float = 0.0            # cubic term: r = f (theta + k1 theta^3)
    cx: float = 960.0
    cy: float = 540.0
    R: float = 830.0           # radius of the usable picture (inside the dark housing), px
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------ pixel <-> ray
    def theta_from_r(self, r):
        """Invert r = f (theta + k1 theta^3) with a few Newton steps (vectorised)."""
        td = np.asarray(r, float) / self.f
        th = td.copy()
        for _ in range(8):
            g = th + self.k1 * th**3 - td
            dg = 1 + 3 * self.k1 * th**2
            th = th - g / np.where(np.abs(dg) < 1e-9, 1e-9, dg)
        return th

    def r_from_theta(self, theta):
        theta = np.asarray(theta, float)
        return self.f * (theta + self.k1 * theta**3)

    def pixel_to_ray(self, u, v):
        """Unit viewing ray(s) in the camera frame, shape (..., 3)."""
        x = np.asarray(u, float) - self.cx
        y = np.asarray(v, float) - self.cy
        r = np.hypot(x, y)
        th = self.theta_from_r(r)
        s = np.sin(th) / np.where(r < 1e-12, 1.0, r)
        s = np.where(r < 1e-12, 1.0 / self.f, s)   # limit sin(th)/r at the centre
        return np.stack([x * s, y * s, np.cos(th)], axis=-1)

    def ray_to_pixel(self, d):
        """Pixel(s) (u, v) of camera-frame direction(s) d, shape (..., 3) -> two arrays."""
        d = np.asarray(d, float)
        n = np.linalg.norm(d, axis=-1)
        th = np.arccos(np.clip(d[..., 2] / n, -1, 1))
        rho = np.hypot(d[..., 0], d[..., 1])
        r = self.r_from_theta(th)
        s = r / np.where(rho < 1e-12, 1.0, rho)
        return self.cx + d[..., 0] * s, self.cy + d[..., 1] * s

    def inside(self, u, v, margin=0.0):
        """True where the pixel lies inside the usable picture circle."""
        return np.hypot(np.asarray(u, float) - self.cx, np.asarray(v, float) - self.cy) <= self.R - margin

    # ------------------------------------------------------------ handy numbers
    def fov_deg(self, half_width_px):
        """Full field of view across a chord of +-half_width_px through the centre."""
        return 2 * math.degrees(float(self.theta_from_r(half_width_px)))

    def summary(self):
        return dict(fov_horizontal_deg=round(self.fov_deg(W / 2), 1),
                    fov_circle_deg=round(self.fov_deg(self.R), 1),
                    fov_diagonal_deg=round(self.fov_deg(math.hypot(W, H) / 2), 1))

    # ------------------------------------------------------------ io
    def to_dict(self):
        d = asdict(self)
        d.update(model="equidistant_poly3", formula="r = f*(theta + k1*theta^3)", width=W, height=H)
        d["meta"] = dict(self.meta, **self.summary())
        return d

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        return cls(**{k: d[k] for k in ("f", "k1", "cx", "cy", "R") if k in d}, meta=d.get("meta", {}))

    @classmethod
    def from_fov(cls, fov_deg, half_width_px=W / 2, **kw):
        """Equidistant lens whose full field of view across +-half_width_px is fov_deg."""
        return cls(f=half_width_px / math.radians(fov_deg / 2), **kw)


# ---------------------------------------------------------------- undistortion for the video
def perspective_maps(lens: Lens, R_cam_from_view=None, out_w=1920, out_h=1080, hfov_deg=100.0):
    """cv2.remap maps that render a pinhole (straight-lines) view from the fisheye frame.

    R_cam_from_view rotates the virtual pinhole camera inside the fisheye camera (identity:
    same optical axis). Returns (map_x, map_y) as float32."""
    fp = (out_w / 2) / math.tan(math.radians(hfov_deg / 2))
    xs, ys = np.meshgrid(np.arange(out_w) - out_w / 2 + 0.5, np.arange(out_h) - out_h / 2 + 0.5)
    d = np.stack([xs / fp, ys / fp, np.ones_like(xs)], axis=-1)
    if R_cam_from_view is not None:
        d = d @ np.asarray(R_cam_from_view).T
    u, v = lens.ray_to_pixel(d)
    return u.astype(np.float32), v.astype(np.float32)


def find_usable_radius(gray_frames, lens: Lens, dark_level=None):
    """Radius (px) of the usable picture around (cx, cy), from the dark housing border.

    The border is the camera housing, not the optical image circle, and it is not perfectly
    round, so take a low percentile of the per-direction border distance along the left and
    right sides (where the border is inside the frame). gray_frames: list of 2-D arrays."""
    mean = np.mean(np.stack([np.asarray(g, float) for g in gray_frames]), axis=0)
    if dark_level is None:
        dark_level = np.percentile(np.r_[mean[:, :40].ravel(), mean[:, -40:].ravel()], 90) + 15
    radii = []
    for ang in np.radians(np.r_[np.arange(-40, 41, 2), np.arange(140, 221, 2)]):
        rs = np.arange(300, 1100)
        x = (lens.cx + rs * np.cos(ang)).astype(int)
        y = (lens.cy + rs * np.sin(ang)).astype(int)
        ok = (x >= 0) & (x < mean.shape[1]) & (y >= 0) & (y < mean.shape[0])
        prof = mean[y[ok], x[ok]]
        # first run of 15 dark pixels going outwards
        dark = prof < dark_level
        run = np.convolve(dark.astype(int), np.ones(15, int), "valid")
        idx = np.where(run == 15)[0]
        if len(idx):
            radii.append(rs[ok][idx[0]])
    return float(np.percentile(radii, 20)) if radii else lens.R
