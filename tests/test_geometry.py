"""Synthetic checks for the geometry code: build a camera with a KNOWN lens and pose, make
noisy observations from it, and check every fit gets the truth back. These are code checks,
not results.

    python -m pytest tests/test_geometry.py -q      (or: python tests/test_geometry.py)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geometry.camera import Camera
from geometry.fit import fit_deer_ruler, fit_lens, fit_pose, leave_one_out, deer_height_estimates
from geometry.lens import Lens

LAT, LON = 59.412076, 17.466778


def truth_camera(lens=None, **kw):
    pose = dict(heading=96.0, tilt=9.0, roll=1.5, height=2.2, de=3.0, dn=-4.0)
    pose.update(kw)
    return Camera("SIM", LAT, LON, 90.0, lens or Lens(f=1000, k1=0.0), **pose)


def test_lens_roundtrip():
    lens = Lens(f=930, k1=0.04)
    u, v = np.meshgrid(np.linspace(200, 1700, 15), np.linspace(50, 1030, 11))
    d = lens.pixel_to_ray(u, v)
    assert np.allclose(np.linalg.norm(d, axis=-1), 1)
    u2, v2 = lens.ray_to_pixel(d)
    assert np.max(np.hypot(u2 - u, v2 - v)) < 1e-6
    assert abs(Lens.from_fov(110).f - 960 / math.radians(55)) < 1e-9


def test_camera_roundtrip_and_conventions():
    cam = truth_camera(roll=0.0, de=0.0, dn=0.0, heading=90.0)
    # the optical axis looks east and down: the centre pixel lands east of the camera
    e, n = cam.pixel_to_ground(960, 540)
    assert e > 5 and abs(n) < 1e-6
    # pixels right of centre land south (camera looks east, so right = south)
    e2, n2 = cam.pixel_to_ground(1300, 700)
    assert n2 < 0
    # above the horizon -> nan
    assert np.isnan(cam.pixel_to_ground(960, 50)[0])
    # world -> pixel -> world
    cam = truth_camera()
    E, N = np.meshgrid(np.linspace(3, 60, 7), np.linspace(-20, 20, 5))
    u, v = cam.local_to_pixel(cam.de + E, cam.dn + N, 0.0)
    e, n = cam.pixel_to_ground(u, v)
    assert np.nanmax(np.hypot(e - cam.de - E, n - cam.dn - N)) < 1e-6
    # lat/lon round trip
    lat, lon = cam.pixel_to_latlon(u, v)
    u2, v2 = cam.latlon_to_pixel(lat, lon)
    assert np.nanmax(np.hypot(u2 - u, v2 - v)) < 1e-3


def _landmarks(cam, pts, noise_px, rng):
    from geometry.coords import sweref_to_latlon
    out = []
    for i, (e, n) in enumerate(pts):
        u, v = cam.local_to_pixel(e, n, 0.0)
        lat, lon = sweref_to_latlon(cam.E0 + e, cam.N0 + n)
        out.append(dict(name=f"lm{i}", u=float(u + rng.normal(0, noise_px)), v=float(v + rng.normal(0, noise_px)),
                        lat=float(lat), lon=float(lon)))
    return out


def test_pose_fit_recovers_truth():
    rng = np.random.default_rng(1)
    true = truth_camera()
    pts = [(true.de + d * math.sin(math.radians(a)), true.dn + d * math.cos(math.radians(a)))
           for d, a in [(5, 70), (8, 120), (12, 95), (18, 60), (25, 130), (35, 85), (50, 110), (70, 75)]]
    lms = _landmarks(true, pts, 2.0, rng)
    prior = Camera("SIM", LAT, LON, 90.0, true.lens)       # recorded heading 90, height 2, tilt 10
    cam, rep = fit_pose(prior, lms)
    assert rep["reproj_rms_px"] < 4
    assert abs(cam.height - true.height) < 0.15, rep
    assert abs(cam.tilt - true.tilt) < 0.7, rep
    assert abs(cam.heading - true.heading) < 1.5, rep
    assert math.hypot(cam.de - true.de, cam.dn - true.dn) < 1.0, rep
    loo = leave_one_out(prior, lms)
    near = [r["err_m"] for r in loo if r["dist_m"] < 20]
    assert np.median(near) < 0.6, loo


def test_far_bearing_landmarks_fix_heading():
    rng = np.random.default_rng(2)
    true = truth_camera()
    pts = [(true.de + 6, true.dn - 1), (true.de + 9, true.dn + 3)]
    lms = _landmarks(true, pts, 1.0, rng)
    # two far tree-line points: only their bearing counts
    for name, (e, n) in (("far1", (true.de + 400, true.dn + 150)), ("far2", (true.de + 350, true.dn - 120))):
        from geometry.coords import sweref_to_latlon
        u, v = true.local_to_pixel(e, n, 15.0)           # a tree top, height irrelevant for bearing
        lat, lon = sweref_to_latlon(true.E0 + e, true.N0 + n)
        lms.append(dict(name=name, u=float(u), v=float(v), lat=float(lat), lon=float(lon), kind="far"))
    prior = Camera("SIM", LAT, LON, 90.0, true.lens)
    cam, rep = fit_pose(prior, lms, free=("heading", "tilt", "roll", "de", "dn"),
                        priors=dict(height0=true.height))
    cam, rep = fit_pose(prior.with_pose(height=true.height), lms, free=("heading", "tilt", "roll", "de", "dn"))
    assert abs(cam.heading - true.heading) < 1.0, rep


def _trunk_lines(cam, camera_name, rng, n=8, noise=0.7):
    """Vertical trunks 4-25 m away, seen from 0.2 m to 12 m high, as pixel polylines."""
    lines = []
    for i in range(n):
        az = math.radians(cam.heading + rng.uniform(-50, 50))
        d = rng.uniform(4, 25)
        e, nn = cam.de + d * math.sin(az), cam.dn + d * math.cos(az)
        z = np.linspace(0.2, 12, 25)
        u, v = cam.local_to_pixel(np.full_like(z, e), np.full_like(z, nn), z)
        ok = cam.lens.inside(u, v) & (v > 0) & (v < 1080)
        if ok.sum() >= 6:
            P = np.c_[u[ok], v[ok]] + rng.normal(0, noise, (ok.sum(), 2))
            lines.append(dict(camera=camera_name, kind="vertical", points=P.tolist()))
    return lines


def test_plumb_line_recovers_focal_length():
    rng = np.random.default_rng(3)
    true_lens = Lens(f=930.0, k1=0.0)
    lines = []
    for name, tilt, roll in (("A", 12.0, 2.0), ("B", 4.0, -1.0), ("C", 8.0, 0.5)):
        cam = truth_camera(lens=true_lens, tilt=tilt, roll=roll)
        lines += _trunk_lines(cam, name, rng)
        # one horizontal straight line (a fallen log / field edge), 8 m away across the view
        e = cam.de + np.linspace(-6, 6, 20) * math.cos(math.radians(cam.heading)) + 8 * math.sin(math.radians(cam.heading))
        n = cam.dn - np.linspace(-6, 6, 20) * math.sin(math.radians(cam.heading)) + 8 * math.cos(math.radians(cam.heading))
        u, v = cam.local_to_pixel(e, n, 0.0)
        ok = true_lens.inside(u, v)
        lines.append(dict(camera=name, kind="straight", points=np.c_[u[ok], v[ok]].tolist()))
    lens, rep = fit_lens(lines, Lens(f=1000.0, k1=0.0), free=("f",))
    assert abs(lens.f - 930) / 930 < 0.02, rep
    assert rep["rms_after_px"] < 1.5, rep
    # the vertical lines also give each camera's tilt and roll
    assert abs(rep["camera_tilt_roll_deg"]["A"][0] - 12.0) < 1.0, rep
    assert abs(rep["camera_tilt_roll_deg"]["A"][1] - 2.0) < 1.0, rep
    # f + k1 together is much less certain: the fit must say so
    _, rep2 = fit_lens(lines, Lens(f=1000.0, k1=0.0), free=("f", "k1"))
    assert rep2["params_std"]["f"] > 3 * rep["params_std"]["f"]


def test_deer_ruler_recovers_height():
    rng = np.random.default_rng(4)
    true = truth_camera(tilt=6.0, roll=0.0)
    boxes = []
    for _ in range(150):
        az = math.radians(true.heading + rng.uniform(-45, 45))
        d = rng.uniform(5, 60)
        e, n = true.de + d * math.sin(az), true.dn + d * math.cos(az)
        Hd = 0.9 * math.exp(rng.normal(0, 0.06))
        uf, vf = true.local_to_pixel(e, n, 0.0)
        ut, vt = true.local_to_pixel(e, n, Hd)
        boxes.append((float(uf) + rng.normal(0, 0.5), float(vt) + rng.normal(0, 0.7), float(vf) + rng.normal(0, 0.7)))
    Hest, _ = deer_height_estimates(true, boxes)
    assert abs(np.median(Hest) - 0.9) < 0.05
    prior = Camera("SIM", LAT, LON, 90.0, true.lens, heading=true.heading, de=true.de, dn=true.dn)
    cam, rep = fit_deer_ruler(prior.with_pose(tilt=6.0), boxes, animal_height=0.9, free=("height",))
    assert abs(cam.height - true.height) / true.height < 0.06, rep
    cam, rep = fit_deer_ruler(prior, boxes, animal_height=0.9, free=("height", "tilt"))
    assert abs(cam.height - true.height) / true.height < 0.15, rep
    assert abs(cam.tilt - true.tilt) < 1.5, rep


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok ", k)
