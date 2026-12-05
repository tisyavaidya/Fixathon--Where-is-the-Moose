"""Calibration fits.

* fit_lens      - plumb-line: lines that are straight in the world must map to great circles
                  (planes through the camera centre). Vertical lines must also share one
                  vertical direction per camera, and horizon points must lie on the plane
                  perpendicular to it. Fits f, k1 (optionally cx, cy) on all cameras at once.
* fit_pose      - height, tilt, roll, heading and a position correction from ground landmarks
                  (pixel <-> lat/lon), plus optional vertical lines / horizon points, with
                  soft priors from Flox's answers.
* leave_one_out - refit without each ground landmark and measure its error on the ground (m).
* fit_deer_ruler- camera height (and tilt) from deer boxes: the foot point and the box height
                  must agree on distance when height and tilt are right.

Landmark dicts: name, u, v, lat, lon, optional kind ('ground' default, or 'far' = only its
bearing counts, e.g. a distant tree-line gap), optional z (m above ground, default 0).
Line dicts: camera, kind ('straight' | 'vertical' | 'horizon'), points [[u, v], ...],
optional distance_m for horizon lines (dip below the true horizon = atan(height / distance)).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

from .camera import POSE_KEYS, Camera, rotation
from .lens import Lens


# Flox's answers -> starting values, soft priors and hard limits
DEFAULT_PRIORS = dict(heading_sigma=10.0, heading_bound=15.0,
                      pos_sigma=5.0, pos_bound=10.0,
                      height0=2.0, height_sigma=None, height_bounds=(0.3, 3.0),
                      tilt_bounds=(-15.0, 60.0), roll_bounds=(-20.0, 20.0),
                      sigma_px=3.0, sigma_line_px=2.0, sigma_horizon_px=4.0)


# =========================================================================== helpers
def _plane_normal(rays):
    """Unit normal of the plane through the origin that best fits the rays (least squares)."""
    _, _, vt = np.linalg.svd(rays, full_matrices=False)
    return vt[-1]


def _vertical_plane_normal(rays, up):
    """Normal of the best plane through the origin that CONTAINS `up` (a vertical line's plane)."""
    q = rays - np.outer(rays @ up, up)
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    n = np.cross(up, vt[0])
    return n / np.linalg.norm(n)


def up_in_camera(tilt_deg, roll_deg):
    """World 'up' expressed in the camera frame (heading does not matter)."""
    return rotation(0.0, tilt_deg, roll_deg).T @ np.array([0.0, 0.0, 1.0])


def _px_per_rad(lens: Lens, P):
    """Local image scale (px per radian) at pixels P: the smaller of the radial (dr/dtheta)
    and tangential (r/sin theta) scales. Turns angular residuals into pixels, so that a
    longer focal length does not look 'better' just because it shrinks the angles."""
    r = np.hypot(P[:, 0] - lens.cx, P[:, 1] - lens.cy)
    th = lens.theta_from_r(r)
    radial = lens.f * (1 + 3 * lens.k1 * th**2)
    tang = np.where(th > 1e-6, r / np.maximum(np.sin(th), 1e-9), lens.f)
    return np.minimum(radial, tang)


def line_residuals(lens: Lens, line, up=None, height=None):
    """Residuals (pixels) of one line's points for a given lens (and camera 'up' vector)."""
    P = np.asarray(line["points"], float)
    rays = lens.pixel_to_ray(P[:, 0], P[:, 1])
    k = _px_per_rad(lens, P)
    kind = line.get("kind", "straight")
    if kind == "straight" or (kind == "vertical" and up is None):
        return np.arcsin(np.clip(rays @ _plane_normal(rays), -1, 1)) * k
    if kind == "vertical":
        return np.arcsin(np.clip(rays @ _vertical_plane_normal(rays, up), -1, 1)) * k
    if kind == "horizon":
        if up is None:
            return np.arcsin(np.clip(rays @ _plane_normal(rays), -1, 1)) * k
        dip = 0.0
        if height is not None and line.get("distance_m"):
            dip = math.atan2(height, float(line["distance_m"]))
        elev = np.arcsin(np.clip(rays @ up, -1, 1))
        return (elev + dip) * k
    raise ValueError(f"unknown line kind {kind!r}")


def _param_std(res, k):
    """1-sigma parameter uncertainty from the Jacobian, scaled by the residual spread."""
    J = res.jac
    dof = max(len(res.fun) - k, 1)
    s2 = float(np.sum(res.fun**2) / dof)
    try:
        cov = np.linalg.pinv(J.T @ J) * s2
        return np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)


# =========================================================================== lens (plumb line)
def fit_lens(lines, lens0: Lens, free=("f", "k1"), cam_tilt0=None, use_horizon=True):
    """Plumb-line fit of the shared lens. Returns (lens, report)."""
    lines = [l for l in lines if len(l["points"]) >= 3 and (use_horizon or l.get("kind") != "horizon")]
    cams = sorted({l["camera"] for l in lines if l.get("kind") in ("vertical", "horizon")})
    cam_tilt0 = cam_tilt0 or {}
    x0, lo, hi = [], [], []
    for k in free:
        x0.append(getattr(lens0, k))
        lo.append({"f": 500, "k1": -0.5, "cx": lens0.cx - 80, "cy": lens0.cy - 80}[k])
        hi.append({"f": 1600, "k1": 0.5, "cx": lens0.cx + 80, "cy": lens0.cy + 80}[k])
    for c in cams:
        x0 += [cam_tilt0.get(c, 10.0), 0.0]
        lo += [-45, -30]
        hi += [80, 30]

    def unpack(x):
        lens = Lens(**{**{k: getattr(lens0, k) for k in ("f", "k1", "cx", "cy", "R")},
                       **dict(zip(free, x[:len(free)]))})
        ups = {c: x[len(free) + 2 * i: len(free) + 2 * i + 2] for i, c in enumerate(cams)}
        return lens, ups

    def resid(x):
        lens, ups = unpack(x)
        out = []
        for l in lines:
            tr = ups.get(l["camera"])
            up = up_in_camera(*tr) if (tr is not None and l.get("kind") in ("vertical", "horizon")) else None
            w = 0.5 if l.get("kind") == "horizon" else 1.0
            out.append(w * line_residuals(lens, l, up))
        return np.concatenate(out)

    r0 = resid(np.array(x0))
    res = least_squares(resid, np.array(x0, float), bounds=(lo, hi), x_scale="jac", loss="soft_l1", f_scale=3.0)
    lens, ups = unpack(res.x)
    std = _param_std(res, len(res.x))
    per_kind = {}
    for l in lines:
        tr = ups.get(l["camera"])
        up = up_in_camera(*tr) if (tr is not None and l.get("kind") in ("vertical", "horizon")) else None
        per_kind.setdefault(l.get("kind", "straight"), []).append(line_residuals(lens, l, up))
    rep = dict(n_lines=len(lines), n_points=int(sum(len(l["points"]) for l in lines)),
               rms_before_px=round(float(np.sqrt(np.mean(r0**2))), 2),
               rms_after_px=round(float(np.sqrt(np.mean(res.fun**2))), 2),
               rms_by_kind_px={k: round(float(np.sqrt(np.mean(np.concatenate(v)**2))), 2) for k, v in per_kind.items()},
               params={k: round(float(v), 5) for k, v in zip(free, res.x)},
               params_std={k: round(float(s), 5) for k, s in zip(free, std)},
               camera_tilt_roll_deg={c: [round(float(a), 2) for a in ups[c]] for c in cams},
               converged=bool(res.success))
    return lens, rep


def scan_focal(lines, lens0: Lens, fs=np.arange(700, 1401, 25)):
    """Plumb-line cost for a range of f with k1 = 0 (shows how sharply the lines pick f)."""
    out = []
    for f in fs:
        l, rep = fit_lens(lines, Lens(f=float(f), k1=0.0, cx=lens0.cx, cy=lens0.cy, R=lens0.R), free=())
        out.append((float(f), rep["rms_after_px"]))
    return out


# =========================================================================== pose
def _landmark_local(cam: Camera, lms):
    lat = np.array([float(l["lat"]) for l in lms])
    lon = np.array([float(l["lon"]) for l in lms])
    e, n = cam.latlon_to_local(lat, lon)
    z = np.array([float(l.get("z") or 0.0) for l in lms])
    return np.asarray(e, float), np.asarray(n, float), z


def fit_pose(cam0: Camera, landmarks=(), lines=(), free=POSE_KEYS, priors=None, tilt_starts=(5, 12, 25),
             robust=True):
    """Fit the camera pose. Returns (camera, report). Needs >= 2 ground landmarks for heading
    + position; with lines only (verticals / horizon), fit just tilt and roll."""
    P = dict(DEFAULT_PRIORS, **(priors or {}))
    free = [k for k in free]
    ground = [l for l in landmarks if (l.get("kind") or "ground") == "ground"]
    far = [l for l in landmarks if (l.get("kind") or "ground") == "far"]
    lines = [l for l in lines if l.get("camera", cam0.name) == cam0.name and len(l["points"]) >= 3]
    ge, gn, gz = _landmark_local(cam0, ground) if ground else (np.zeros(0),) * 3
    guv = np.array([[float(l["u"]), float(l["v"])] for l in ground]).reshape(-1, 2)
    fe, fn, _ = _landmark_local(cam0, far) if far else (np.zeros(0),) * 3
    fuv = np.array([[float(l["u"]), float(l["v"])] for l in far]).reshape(-1, 2)

    bounds = dict(heading=(cam0.heading0 - P["heading_bound"], cam0.heading0 + P["heading_bound"]),
                  tilt=P["tilt_bounds"], roll=P["roll_bounds"], height=P["height_bounds"],
                  de=(-P["pos_bound"], P["pos_bound"]), dn=(-P["pos_bound"], P["pos_bound"]),
                  f=(cam0.lens.f * 0.75, cam0.lens.f * 1.35), k1=(-0.4, 0.4))
    f_px = cam0.lens.f
    lens_free = [k for k in free if k in ("f", "k1")]

    def make(x):
        kv = dict(zip(free, x))
        lens_kw = {k: kv.pop(k) for k in lens_free}
        c = cam0.with_pose(**kv)
        if lens_kw:      # refine the lens jointly (e.g. with landmarks; see lens_fit.py)
            L0 = cam0.lens
            c.lens = Lens(**{**dict(f=L0.f, k1=L0.k1, cx=L0.cx, cy=L0.cy, R=L0.R), **lens_kw}, meta=L0.meta)
        return c

    def resid(x):
        c = make(x)
        out = []
        if len(ground):
            u, v = c.local_to_pixel(ge, gn, gz)
            out += [(u - guv[:, 0]) / P["sigma_px"], (v - guv[:, 1]) / P["sigma_px"]]
        if len(far):
            w = c.pixel_to_world_ray(fuv[:, 0], fuv[:, 1])
            az_pix = np.arctan2(w[:, 0], w[:, 1])
            az_map = np.arctan2(fe - c.de, fn - c.dn)
            d = (az_pix - az_map + np.pi) % (2 * np.pi) - np.pi
            out.append(d * f_px / P["sigma_px"])
        if lines:
            up = c.R.T @ np.array([0.0, 0.0, 1.0])
            for l in lines:
                sig = P["sigma_horizon_px"] if l.get("kind") == "horizon" else P["sigma_line_px"]
                out.append(line_residuals(c.lens, l, up, c.height) / sig)
        # soft priors
        if "heading" in free:
            out.append(np.atleast_1d((c.heading - cam0.heading0) / P["heading_sigma"]))
        if "de" in free:
            out.append(np.atleast_1d(c.de / P["pos_sigma"]))
        if "dn" in free:
            out.append(np.atleast_1d(c.dn / P["pos_sigma"]))
        if "height" in free and P.get("height_sigma"):
            out.append(np.atleast_1d((c.height - P["height0"]) / P["height_sigma"]))
        return np.concatenate(out) if out else np.zeros(1)

    lo = np.array([bounds[k][0] for k in free], float)
    hi = np.array([bounds[k][1] for k in free], float)
    best = None
    for t0 in tilt_starts:
        start = {**cam0.pose, "tilt": t0, "height": P["height0"] if "height" in free else cam0.height,
                 "f": cam0.lens.f, "k1": cam0.lens.k1}
        x0 = np.clip([start[k] for k in free], lo + 1e-6, hi - 1e-6)
        r = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac",
                          loss="soft_l1" if robust else "linear", f_scale=2.0)
        if best is None or r.cost < best.cost:
            best = r
    cam = make(best.x)
    std = _param_std(best, len(free))
    rep = dict(free=list(free), n_ground=len(ground), n_far=len(far), n_lines=len(lines),
               cost=round(float(best.cost), 3), converged=bool(best.success),
               pose={k: round(float(getattr(cam, k)), 3) for k in POSE_KEYS},
               lens=dict(f=round(float(cam.lens.f), 2), k1=round(float(cam.lens.k1), 4)),
               pose_std={k: round(float(s), 3) for k, s in zip(free, std)},
               at_bound=[k for k, x, a, b in zip(free, best.x, lo, hi) if min(x - a, b - x) < 1e-3 * (b - a)])
    if len(ground):
        u, v = cam.local_to_pixel(ge, gn, gz)
        err_px = np.hypot(u - guv[:, 0], v - guv[:, 1])
        pe, pn = cam.pixel_to_ground(guv[:, 0], guv[:, 1])
        err_m = np.hypot(pe - ge, pn - gn)
        dist = np.hypot(ge - cam.de, gn - cam.dn)
        rep["reproj_rms_px"] = round(float(np.sqrt(np.mean(err_px**2))), 2)
        rep["landmarks"] = [dict(name=l.get("name", f"lm{i}"), dist_m=round(float(d), 1), reproj_px=round(float(p), 1),
                                 ground_err_m=(round(float(m), 2) if np.isfinite(m) else None))
                            for i, (l, d, p, m) in enumerate(zip(ground, dist, err_px, err_m))]
    rep["pos_shift_m"] = round(float(math.hypot(cam.de, cam.dn)), 2)
    rep["heading_shift_deg"] = round(float(cam.heading - cam0.heading0), 2)
    cam.meta = dict(cam0.meta, fit=rep)
    return cam, rep


def leave_one_out(cam0: Camera, landmarks, lines=(), **kw):
    """Refit without each ground landmark; error (m) of that landmark on the ground."""
    ground = [l for l in landmarks if (l.get("kind") or "ground") == "ground"]
    rows = []
    for i, lm in enumerate(ground):
        rest = [l for l in landmarks if l is not lm]
        if sum((l.get("kind") or "ground") == "ground" for l in rest) < 2:
            continue
        cam, _ = fit_pose(cam0, rest, lines, **kw)
        e, n, _ = _landmark_local(cam, [lm])
        pe, pn = cam.pixel_to_ground(float(lm["u"]), float(lm["v"]))
        err = float(np.hypot(pe - e[0], pn - n[0]))
        dist = float(np.hypot(e[0] - cam.de, n[0] - cam.dn))
        rows.append(dict(name=lm.get("name", f"lm{i}"), dist_m=round(dist, 1),
                         err_m=round(err, 2) if np.isfinite(err) else None,
                         rel_err=round(err / dist, 3) if np.isfinite(err) and dist > 0 else None))
    return rows


# =========================================================================== deer as the ruler
def deer_height_estimates(cam: Camera, boxes):
    """Implied animal height (m) per box for this camera pose, plus foot distance (m).

    boxes: array (n, 3) of (u_centre, v_top, v_foot) in pixels. The foot ray gives the ground
    distance d; the head ray, followed out to the same horizontal distance, gives the height."""
    b = np.asarray(boxes, float)
    wf = cam.pixel_to_world_ray(b[:, 0], b[:, 2])
    wt = cam.pixel_to_world_ray(b[:, 0], b[:, 1])
    ok = wf[:, 2] < -1e-6
    s = np.where(ok, cam.height / np.where(ok, -wf[:, 2], 1), np.nan)
    d = s * np.hypot(wf[:, 0], wf[:, 1])
    st = d / np.maximum(np.hypot(wt[:, 0], wt[:, 1]), 1e-9)
    Hest = cam.height + st * wt[:, 2]
    return Hest, d


def fit_deer_ruler(cam0: Camera, boxes, animal_height=0.9, free=("height", "tilt"), priors=None,
                   min_dist=0.0, max_dist=1e9):
    """Fit camera height (and tilt/roll) so that every deer box implies the same animal height.

    The absolute height scales with `animal_height` (h ~ H_animal); the tilt comes from how the
    implied size changes across the frame, which needs deer at a range of distances."""
    P = dict(DEFAULT_PRIORS, **(priors or {}))
    b = np.asarray(boxes, float)
    bounds = dict(height=P["height_bounds"], tilt=P["tilt_bounds"], roll=P["roll_bounds"])
    free = list(free)
    lo = np.array([bounds[k][0] for k in free])
    hi = np.array([bounds[k][1] for k in free])

    def make(x):
        return cam0.with_pose(**dict(zip(free, x)))

    def resid(x):
        c = make(x)
        Hest, d = deer_height_estimates(c, b)
        r = np.log(np.clip(Hest, 1e-3, None) / animal_height)
        r = np.where(np.isfinite(r), r, 3.0)    # feet above the horizon -> big penalty
        return r / 0.15

    best = None
    for t0 in ((cam0.tilt,) if "tilt" not in free else (3, 8, 15, 25)):
        x0 = np.clip([{**cam0.pose, "tilt": t0}[k] for k in free], lo + 1e-6, hi - 1e-6)
        r = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=1.0, x_scale="jac")
        if best is None or r.cost < best.cost:
            best = r
    cam = make(best.x)
    Hest, d = deer_height_estimates(cam, b)
    ok = np.isfinite(Hest) & (d >= min_dist) & (d <= max_dist)
    std = _param_std(best, len(free))
    bands = {}
    for a, z in ((0, 10), (10, 25), (25, 50), (50, 1e9)):
        m = ok & (d >= a) & (d < z)
        if m.sum():
            bands[f"{a}-{z if z < 1e9 else 'inf'} m"] = dict(n=int(m.sum()), median_height_m=round(float(np.median(Hest[m])), 2))
    rep = dict(n_boxes=int(len(b)), n_used=int(ok.sum()), animal_height_m=animal_height, free=free,
               pose={k: round(float(getattr(cam, k)), 3) for k in free},
               pose_std={k: round(float(s), 3) for k, s in zip(free, std)},
               implied_height_median_m=round(float(np.median(Hest[ok])), 3) if ok.any() else None,
               implied_height_spread=round(float(np.median(np.abs(np.log(Hest[ok] / animal_height)))), 3) if ok.any() else None,
               by_distance=bands, converged=bool(best.success))
    return cam, rep
