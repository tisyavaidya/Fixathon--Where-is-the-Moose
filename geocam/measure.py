"""Per-detection measurements: map position, distance, size, uncertainty."""
from __future__ import annotations
import math
import numpy as np
from .geo import to_wgs84

# Rough standing bounding-box heights (m) used only as a plausibility check
# and for the "bbox height only" baseline. Treat as priors, not truth.
SPECIES_HEIGHT_M = {
    "moose": (1.7, 2.3),
    "red_deer": (1.1, 1.6),
    "roe_deer": (0.6, 0.9),
    "wild_boar": (0.7, 1.0),
    "person": (1.55, 1.95),
}


def foot_point(b):   # b = (x1, y1, x2, y2)
    return np.array([(b[0] + b[2]) / 2, b[3]], float)


def top_point(b):
    return np.array([(b[0] + b[2]) / 2, b[1]], float)


def position_cov(calib, uv, sigma_px=(3.0, 3.0)):
    """2x2 map covariance (m^2) from pixel noise of the foot point (finite-diff Jacobian)."""
    J = np.zeros((2, 2))
    for k in range(2):
        e = np.zeros(2); e[k] = 0.5
        J[:, k] = (calib.img_to_map(uv + e)[0] - calib.img_to_map(uv - e)[0]) / 1.0
    S = np.diag(np.square(sigma_px))
    return J @ S @ J.T


def height_from_pose(calib, b, foot_uv=None, top_uv=None):
    """Animal height: intersect the ray through the bbox top with the vertical
    line standing on the projected foot point. Needs calib pose (K set).
    foot_uv/top_uv override the box (e.g. after lens undistortion)."""
    fu = foot_point(b) if foot_uv is None else np.asarray(foot_uv, float)
    tu = top_point(b) if top_uv is None else np.asarray(top_uv, float)
    P = calib.img_to_map(fu)[0] - calib.origin
    P = np.array([P[0], P[1], 0.0])
    C, d = calib.pixel_ray(tu)
    z = np.array([0, 0, 1.0])
    # closest points between C + a d and P + s z
    w0 = C - P
    a_, b_, c_ = d @ d, d @ z, z @ z
    d_, e_ = d @ w0, z @ w0
    den = a_ * c_ - b_ * b_
    if abs(den) < 1e-9:
        return float("nan")
    s = (a_ * e_ - b_ * d_) / den
    return float(s)


def measure(calib, b, sigma_px=(3.0, 3.0), species=None, crs="sweref"):
    uv = foot_point(b)
    out = dict(valid=bool(calib.is_below_horizon(uv)[0]))
    E, N = calib.img_to_map(uv)[0]
    lat, lon = to_wgs84(E, N, crs)
    cov = position_cov(calib, uv, sigma_px)
    out.update(E=E, N=N, lat=float(lat), lon=float(lon),
               sigma_m=float(math.sqrt(max(np.linalg.eigvalsh(cov)))), cov=cov)
    if calib.R is not None:
        cam = calib.camera_position
        out["ground_dist_m"] = float(math.hypot(E - cam[0], N - cam[1]))
        out["height_m"] = height_from_pose(calib, b)
        h = out["height_m"]
        if species in SPECIES_HEIGHT_M and math.isfinite(h):     # no height -> no verdict
            lo, hi = SPECIES_HEIGHT_M[species]
            out["size_check"] = "ok" if lo * 0.8 <= h <= hi * 1.2 else ("too_small" if h < lo else "too_large")
    return out


def baseline_bbox_height(b, f_px, cam_E, cam_N, cam_heading_deg, cx, species_h_m):
    """No-map baseline: distance from bbox pixel height + an assumed animal
    height, direction from the known camera heading + pixel column."""
    h_px = max(b[3] - b[1], 1.0)
    dist = f_px * species_h_m / h_px
    az = math.radians(cam_heading_deg) + math.atan2((b[0] + b[2]) / 2 - cx, f_px)
    return cam_E + dist * math.sin(az), cam_N + dist * math.cos(az), dist
