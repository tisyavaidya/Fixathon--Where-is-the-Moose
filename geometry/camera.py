"""Camera pose on flat ground: pixel <-> ground point.

Local ground frame: metres east (e), north (n) and up (z) from the RECORDED camera position
(the phone-GPS point in cameras.json) at ground level. The fitted camera sits at
(de, dn, height) in that frame, so de/dn is the position correction.

Angles: heading = compass direction of the optical axis (0 north, 90 east, clockwise);
tilt = how far the axis points below the horizon (positive = down); roll = rotation about the
axis (positive = image content turns counter-clockwise, i.e. camera turned clockwise).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from .coords import latlon_to_sweref, sweref_to_latlon
from .lens import Lens

POSE_KEYS = ("heading", "tilt", "roll", "height", "de", "dn")


def rotation(heading_deg, tilt_deg, roll_deg):
    """3x3 matrix whose columns are the camera's right, down and forward axes in (e, n, z)."""
    y, p, r = (math.radians(a) for a in (heading_deg, tilt_deg, roll_deg))
    fwd = np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), -math.sin(p)])
    r0 = np.array([math.cos(y), -math.sin(y), 0.0])
    d0 = np.cross(fwd, r0)
    right = math.cos(r) * r0 + math.sin(r) * d0
    down = -math.sin(r) * r0 + math.cos(r) * d0
    return np.stack([right, down, fwd], axis=1)


@dataclass
class Camera:
    name: str
    lat0: float                 # recorded position (cameras.json)
    lon0: float
    heading0: float             # recorded heading
    lens: Lens = field(default_factory=Lens)
    heading: float = None
    tilt: float = 10.0
    roll: float = 0.0
    height: float = 2.0
    de: float = 0.0
    dn: float = 0.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.heading is None:
            self.heading = float(self.heading0)
        self.E0, self.N0 = (float(x) for x in latlon_to_sweref(self.lat0, self.lon0))

    # ------------------------------------------------------------ pose access
    @property
    def pose(self):
        return {k: float(getattr(self, k)) for k in POSE_KEYS}

    def with_pose(self, **kw):
        c = Camera(self.name, self.lat0, self.lon0, self.heading0, self.lens, **{**self.pose, **kw}, meta=dict(self.meta))
        return c

    @property
    def R(self):
        return rotation(self.heading, self.tilt, self.roll)

    @property
    def C(self):
        return np.array([self.de, self.dn, self.height])

    def camera_en(self):
        """Fitted camera position in SWEREF 99 TM metres."""
        return self.E0 + self.de, self.N0 + self.dn

    def camera_latlon(self):
        E, N = self.camera_en()
        lat, lon = sweref_to_latlon(E, N)
        return float(lat), float(lon)

    # ------------------------------------------------------------ pixel -> world
    def pixel_to_world_ray(self, u, v):
        return self.lens.pixel_to_ray(u, v) @ self.R.T

    def pixel_to_ground(self, u, v, ground_z=0.0):
        """Ground point(s) in the local frame (e, n) for pixel(s); nan where the ray does not
        hit the ground in front of the camera (at or above the horizon)."""
        w = self.pixel_to_world_ray(u, v)
        wz = w[..., 2]
        ok = wz < -1e-6
        s = np.where(ok, (self.height - ground_z) / np.where(ok, -wz, 1.0), np.nan)
        e = self.de + s * w[..., 0]
        n = self.dn + s * w[..., 1]
        return e, n

    def pixel_to_offset(self, u, v):
        """(east_m, north_m) of the ground point relative to the FITTED camera position."""
        e, n = self.pixel_to_ground(u, v)
        return e - self.de, n - self.dn

    def pixel_to_sweref(self, u, v):
        e, n = self.pixel_to_ground(u, v)
        return self.E0 + e, self.N0 + n

    def pixel_to_latlon(self, u, v):
        E, N = self.pixel_to_sweref(u, v)
        lat, lon = sweref_to_latlon(E, N)
        bad = ~np.isfinite(np.asarray(E, float))
        return np.where(bad, np.nan, lat), np.where(bad, np.nan, lon)

    # ------------------------------------------------------------ world -> pixel
    def local_to_pixel(self, e, n, z=0.0):
        X = np.stack(np.broadcast_arrays(np.asarray(e, float), np.asarray(n, float), np.asarray(z, float)), axis=-1)
        d = (X - self.C) @ self.R
        return self.lens.ray_to_pixel(d)

    def latlon_to_local(self, lat, lon):
        E, N = latlon_to_sweref(lat, lon)
        return np.asarray(E) - self.E0, np.asarray(N) - self.N0

    def latlon_to_pixel(self, lat, lon, z=0.0):
        e, n = self.latlon_to_local(lat, lon)
        return self.local_to_pixel(e, n, z)

    # ------------------------------------------------------------ scene helpers
    def horizon_pixels(self, n=181):
        """Pixels of the true horizon (elevation 0) across the view, inside the picture circle."""
        az = np.radians(np.linspace(-100, 100, n)) + math.radians(self.heading)
        d = np.stack([np.sin(az), np.cos(az), np.zeros_like(az)], axis=-1) @ self.R
        u, v = self.lens.ray_to_pixel(d)
        keep = (d[:, 2] > 0) & self.lens.inside(u, v)
        return u[keep], v[keep]

    def ground_ring_pixels(self, radius_m, n=241):
        """Pixels of a circle of radius_m on the ground around the camera (distance rings)."""
        az = np.linspace(0, 2 * np.pi, n)
        e, n_ = self.de + radius_m * np.sin(az), self.dn + radius_m * np.cos(az)
        d = (np.stack([e, n_, np.zeros_like(e)], -1) - self.C) @ self.R
        u, v = self.lens.ray_to_pixel(d)
        keep = (d[:, 2] > 0) & self.lens.inside(u, v)
        return np.where(keep, u, np.nan), np.where(keep, v, np.nan)

    # ------------------------------------------------------------ io
    def to_dict(self):
        lat, lon = self.camera_latlon()
        return dict(camera=self.name,
                    recorded=dict(lat=self.lat0, lon=self.lon0, heading_deg=self.heading0),
                    pose=dict(heading_deg=round(self.heading, 3), tilt_deg=round(self.tilt, 3),
                              roll_deg=round(self.roll, 3), height_m=round(self.height, 3),
                              de_m=round(self.de, 3), dn_m=round(self.dn, 3)),
                    lat=round(lat, 7), lon=round(lon, 7),
                    sweref99tm=[round(x, 2) for x in self.camera_en()],
                    meta=self.meta)

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=1)

    @classmethod
    def load(cls, path, lens: Lens):
        with open(path) as fh:
            d = json.load(fh)
        p, r = d["pose"], d["recorded"]
        return cls(d["camera"], r["lat"], r["lon"], r["heading_deg"], lens,
                   heading=p["heading_deg"], tilt=p["tilt_deg"], roll=p["roll_deg"], height=p["height_m"],
                   de=p["de_m"], dn=p["dn_m"], meta=d.get("meta", {}))
