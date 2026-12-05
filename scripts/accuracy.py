"""Headline accuracy numbers -> results/accuracy.json (flat, for the app and the video),
plus an overlay per camera (distance rings + horizon drawn into the frame).

    python scripts/accuracy.py

There is no ground truth, so every number is one of:
  * a fit residual (lens lines, landmarks), or leave-one-out landmark error (when landmarks exist),
  * an agreement between two independent methods (horizon/trunk tilt vs deer tilt),
  * a deer-size consistency (spread of implied animal heights),
  * a predicted error budget: Monte Carlo over what we still do not know (tilt, height, heading,
    GPS position, focal length, foot pixel) -> 90% error radius by distance band.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geometry.io import deer_boxes, load_camera, load_lens, recorded_cameras, read_landmarks, read_lines

BANDS = ((0, 10), (10, 25), (25, 50), (50, 100))


def band_name(lo, hi):
    return f"{lo}-{int(hi) if hi < 1e9 else 'inf'}m"


def error_budget(cam, sig, n=300, seed=0):
    """Monte Carlo, by distance band: 90% error of the RANGE (distance from the camera: tilt,
    height, lens, pixel) and 90% radius of the MAP position (also heading and GPS)."""
    rng = np.random.default_rng(seed)
    # foot points spread over the lower part of the picture, inside the usable circle
    uu, vv = np.meshgrid(np.linspace(cam.lens.cx - 700, cam.lens.cx + 700, 15), np.linspace(cam.lens.cy - 250, 1075, 40))
    uu, vv = uu.ravel(), vv.ravel()
    ok = cam.lens.inside(uu, vv, margin=20)
    uu, vv = uu[ok], vv[ok]
    e0, n0 = cam.pixel_to_ground(uu, vv)
    d0 = np.hypot(e0 - cam.de, n0 - cam.dn)
    good = np.isfinite(d0)
    uu, vv, e0, n0, d0 = uu[good], vv[good], e0[good], n0[good], d0[good]
    E = np.empty((n, len(uu)))
    N = np.empty((n, len(uu)))
    for i in range(n):
        c = cam.with_pose(tilt=cam.tilt + rng.normal(0, sig["tilt"]),
                          height=cam.height * np.exp(rng.normal(0, sig["height_rel"])),
                          heading=cam.heading + rng.normal(0, sig["heading"]),
                          roll=cam.roll + rng.normal(0, sig["roll"]),
                          de=cam.de + rng.normal(0, sig["pos"]), dn=cam.dn + rng.normal(0, sig["pos"]))
        c.lens = type(cam.lens)(f=cam.lens.f * np.exp(rng.normal(0, sig["f_rel"])), k1=cam.lens.k1,
                                cx=cam.lens.cx, cy=cam.lens.cy, R=cam.lens.R)
        E[i], N[i] = c.pixel_to_ground(uu + rng.normal(0, sig["px"], len(uu)), vv + rng.normal(0, sig["px"], len(uu)))
    err = np.hypot(E - e0, N - n0)
    lost = ~np.isfinite(err)
    err = np.where(lost, np.inf, err)
    r90 = np.percentile(err, 90, axis=0)
    out = {}
    for lo, hi in BANDS:
        m = (d0 >= lo) & (d0 < hi)
        if m.any():
            v = r90[m]
            out[band_name(lo, hi)] = dict(n_pixels=int(m.sum()),
                                          median_r90_m=(round(float(np.median(v)), 1) if np.isfinite(np.median(v)) else None),
                                          median_r90_pct=(round(float(np.median(v / d0[m])) * 100, 0) if np.isfinite(np.median(v)) else None),
                                          share_lost=round(float(lost[:, m].mean()), 3))
    return out


def range_budget(cam, sig, n=300, seed=1):
    """90% error of the distance from the camera (heading and GPS do not matter for it)."""
    return error_budget(cam, dict(sig, heading=0.0, pos=0.0), n=n, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="calib")
    ap.add_argument("--report_dir", default="results/geometry")
    ap.add_argument("--out", default="results/accuracy.json")
    ap.add_argument("--sigma_heading", type=float, default=10.0, help="deg, without landmarks (Flox: ~10)")
    ap.add_argument("--sigma_pos", type=float, default=3.0, help="m per axis, phone GPS, without landmarks")
    ap.add_argument("--sigma_px", type=float, default=3.0)
    ap.add_argument("--frames", default=os.path.join("data", "flox_frames"))
    a = ap.parse_args()
    lens = load_lens(a.calib)
    lrep = json.load(open(os.path.join(a.report_dir, "lens_report.json"))) if os.path.exists(
        os.path.join(a.report_dir, "lens_report.json")) else {}
    flat = {"lens_f_px": round(lens.f, 1),
            "lens_f_std_px": lens.meta.get("f_std_px"),
            "lens_line_rms_px": lens.meta.get("rms_px"),
            "lens_fov_circle_deg": lens.meta.get("fov_circle_deg"),
            "lens_fov_width_deg": lens.meta.get("fov_horizontal_deg"),
            "lens_n_lines": lens.meta.get("n_lines")}
    if "diagnostic_f_k1" in lrep:
        flat["lens_alt_f_k1_fov_width_deg"] = lrep["diagnostic_f_k1"].get("fov_horizontal_deg")
    detail = {}
    for cam_name in recorded_cameras():
        cam = load_camera(cam_name, a.calib, lens)
        k = cam_name[-3:]
        flat[f"{k}_fitted"] = bool(cam.meta.get("fitted"))
        flat[f"{k}_method"] = cam.meta.get("method", "prior")
        flat[f"{k}_height_m"] = round(cam.height, 2)
        flat[f"{k}_tilt_deg"] = round(cam.tilt, 2)
        flat[f"{k}_roll_deg"] = round(cam.roll, 2)
        flat[f"{k}_heading_deg"] = round(cam.heading, 1)
        flat[f"{k}_shift_m"] = round(float(np.hypot(cam.de, cam.dn)), 1)
        if "tilt_gravity_deg" in cam.meta:
            flat[f"{k}_tilt_lines_deg"] = cam.meta["tilt_gravity_deg"]
            flat[f"{k}_ground_slope_deg"] = cam.meta.get("ground_slope_deg")
        rp = os.path.join(a.report_dir, f"{cam_name}_ruler.json")
        if os.path.exists(rp):
            r = json.load(open(rp))
            use = r.get("recommended", "B")
            key = {"A": "A_height_only", "B": "B_height_and_tilt", "C": "C_tilt_only_fixed_height"}[use]
            flat[f"{k}_deer_boxes"] = r["n_boxes"]
            flat[f"{k}_deer_fit"] = use
            flat[f"{k}_deer_size_spread_pct"] = round(100 * r[key]["implied_height_spread"], 1)
            flat[f"{k}_tilt_deer_minus_lines_deg"] = r.get("tilt_agreement_deg")
            for s in ("height_if_animal_0.75m", "height_if_animal_1.05m"):
                if s in r:
                    flat[f"{k}_{s}"] = r[s]
        pp = os.path.join(a.report_dir, f"{cam_name}_pose.json")
        has_landmarks = False
        if os.path.exists(pp):
            p = json.load(open(pp))
            if p.get("n_ground", 0) >= 4 and "leave_one_out_median_m" in p:
                has_landmarks = True
                flat[f"{k}_landmarks"] = p["n_ground"]
                flat[f"{k}_reproj_rms_px"] = p.get("reproj_rms_px")
                flat[f"{k}_loo_median_m"] = p["leave_one_out_median_m"]
                for b, v in p.get("leave_one_out_by_band", {}).items():
                    flat[f"{k}_loo_{b.replace(' ', '')}_median_m"] = v["median_m"]
        # where the deer are, by distance
        B = deer_boxes(cam_name, lens=lens, min_score=0.5, min_h_px=6)
        if B:
            arr = np.array([b[2:5] for b in B])
            e, n = cam.pixel_to_offset(arr[:, 0], arr[:, 2])
            d = np.hypot(e, n)
            flat[f"{k}_deer_dist_median_m"] = round(float(np.nanmedian(d)), 1)
            flat[f"{k}_deer_dist_p90_m"] = round(float(np.nanpercentile(d, 90)), 1)
        # error budget
        std = cam.meta.get("pose_std", {})
        sig = dict(tilt=max(std.get("tilt", 2.0), 0.5), roll=0.5,
                   height_rel=max(std.get("height", 0.3) / cam.height, 0.15 if "height" in std else 0.15),
                   heading=1.0 if has_landmarks else a.sigma_heading, pos=0.5 if has_landmarks else a.sigma_pos,
                   f_rel=max((lens.meta.get("f_std_px") or 30) / lens.f, 0.03), px=a.sigma_px)
        eb = error_budget(cam, sig)
        rb = range_budget(cam, sig)
        detail[cam_name] = dict(sigmas=sig, map_error_budget=eb, range_error_budget=rb)
        for b, v in rb.items():
            flat[f"{k}_range_err90_{b}_m"] = v["median_r90_m"]
            flat[f"{k}_range_err90_{b}_pct"] = v["median_r90_pct"]
        for b, v in eb.items():
            flat[f"{k}_map_err90_{b}_m"] = v["median_r90_m"]
        # horizon check against the CURRENT pose: traced tree line vs computed horizon
        hz = [l for l in (read_lines(os.path.join(a.calib, "lines.json"), cam_name)
                          if os.path.exists(os.path.join(a.calib, "lines.json")) else []) if l["kind"] == "horizon"]
        if hz:
            from geometry.fit import line_residuals
            up = cam.R.T @ np.array([0.0, 0.0, 1.0])
            r = np.concatenate([line_residuals(cam.lens, l, up, cam.height) for l in hz])
            flat[f"{k}_treeline_vs_horizon_px"] = round(float(np.median(r)), 1)
            flat[f"{k}_treeline_vs_horizon_deg"] = round(float(np.degrees(np.median(r) / cam.lens.f)), 2)
        # overlay with distance rings and horizon
        fr = os.path.join(a.frames, f"{cam_name}_background.jpg")
        if os.path.exists(fr):
            from fit_pose import overlay
            lms_p = os.path.join(a.calib, f"{cam_name}_landmarks.csv")
            lms = read_landmarks(lms_p) if os.path.exists(lms_p) else []
            lines = read_lines(os.path.join(a.calib, "lines.json"), cam_name) if os.path.exists(
                os.path.join(a.calib, "lines.json")) else []
            cv2.imwrite(os.path.join(a.report_dir, f"{cam_name}_overlay.jpg"), overlay(cam, cv2.imread(fr), lms, lines))
    flat["note"] = ("No ground truth. range_err90 = predicted 90% error of the distance from the camera "
                    "(tilt, height, lens, foot pixel); map_err90 = 90% radius of the map position, which "
                    "adds the hand-set heading (+-10 deg) and phone GPS (+-3 m) until landmarks are fitted.")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(flat, open(a.out, "w"), indent=1)
    json.dump(detail, open(os.path.join(a.report_dir, "error_budget.json"), "w"), indent=1)
    print(json.dumps(flat, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    main()
