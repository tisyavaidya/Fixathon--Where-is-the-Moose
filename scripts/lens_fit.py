"""Fit the shared fisheye lens from traced lines (plumb-line method) -> calib/lens.json.

    python scripts/lens_fit.py --lines calib/lines.json --out calib/lens.json

What it does:
  1. scans f with the pure equidistant model (k1 = 0) and plots the line error against f,
     with the three readings of Flox's "110 deg" marked (across the visible circle, the frame
     width, the diagonal);
  2. fits f (default) - plus per camera tilt/roll from the vertical trunks and the horizon;
     lines that disagree badly (> 2.5x the median error) are dropped and the fit repeated;
  3. also fits f + k1 as a diagnostic (reported, not used unless --free f k1);
  4. measures the usable picture radius inside the dark housing;
  5. writes undistorted (straight-line) views for the video.
Outputs: calib/lens.json, results/geometry/lens_report.json, lens_fscan.png, undistort_<camera>.jpg
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geometry.fit import fit_lens, line_residuals, scan_focal, up_in_camera
from geometry.io import DATA, events
from geometry.lens import Lens, find_usable_radius, perspective_maps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", default="calib/lines.json")
    ap.add_argument("--out", default="calib/lens.json")
    ap.add_argument("--report_dir", default="results/geometry")
    ap.add_argument("--free", nargs="+", default=["f"], help="lens parameters to fit: f, k1, cx, cy")
    ap.add_argument("--f0", type=float, default=960 / math.radians(55), help="start: 110 deg across the width")
    ap.add_argument("--max_snap_rms", type=float, default=2.0, help="skip traced lines whose snap was noisier than this (px)")
    ap.add_argument("--no_horizon", action="store_true", help="fit on trunks only")
    ap.add_argument("--fixed_fov", type=float, help="FALLBACK: skip the fit, f from this FOV across the width")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--frames", default="data/flox_frames")
    a = ap.parse_args()
    os.makedirs(a.report_dir, exist_ok=True)

    lines = json.load(open(a.lines))["lines"]
    lines = [l for l in lines if (l.get("snap_rms_px") or 0) <= a.max_snap_rms and len(l["points"]) >= 5]
    lens0 = Lens(f=a.f0)
    rep = dict(n_lines_in=len(lines))

    if a.fixed_fov:
        lens = Lens.from_fov(a.fixed_fov)
        rep.update(method=f"fixed: {a.fixed_fov} deg across the 1920 px width (fallback, no fit)")
    else:
        # 1. scan
        scan = scan_focal(lines, lens0)
        rep["f_scan"] = scan
        # 2. fit, drop outlier lines, refit
        lens, fr = fit_lens(lines, lens0, free=tuple(a.free), use_horizon=not a.no_horizon)
        ups = fr["camera_tilt_roll_deg"]
        per_line = []
        for l in lines:
            tr = ups.get(l["camera"])
            up = up_in_camera(*tr) if tr and l["kind"] in ("vertical", "horizon") else None
            r = line_residuals(lens, l, up)
            per_line.append(float(np.sqrt(np.mean(r**2))))
        med = float(np.median(per_line))
        keep = [l for l, e in zip(lines, per_line) if e <= max(2.5 * med, 1.5)]
        dropped = [f"{l['camera'][-3:]}:{l.get('name')} ({e:.1f}px)" for l, e in zip(lines, per_line) if e > max(2.5 * med, 1.5)]
        if dropped:
            lens, fr = fit_lens(keep, lens0, free=tuple(a.free), use_horizon=not a.no_horizon)
        rep.update(method="plumb-line fit", fit=fr, dropped_lines=dropped,
                   per_line_rms_px={f"{l['camera'][-3:]}:{l.get('name')}": round(e, 2) for l, e in zip(lines, per_line)})
        # 3. diagnostic: f + k1
        if "k1" not in a.free:
            l2, fr2 = fit_lens(keep, lens0, free=("f", "k1"), use_horizon=not a.no_horizon)
            rep["diagnostic_f_k1"] = dict(f=round(l2.f, 1), k1=round(l2.k1, 4), std=fr2["params_std"],
                                          rms_px=fr2["rms_after_px"],
                                          fov_horizontal_deg=round(l2.fov_deg(960), 1))
        # plot the scan
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fs, cs = zip(*scan)
            fig, ax = plt.subplots(figsize=(7, 3.6))
            ax.plot(fs, cs, "-o", ms=3, color="#2a6f97")
            for f, lab in ((830 / math.radians(55), "110° across visible circle"), (960 / math.radians(55), "110° across width"),
                           (math.hypot(960, 540) / math.radians(55), "110° across diagonal")):
                ax.axvline(f, ls="--", color="#999")
                ax.text(f, max(cs), lab, rotation=90, va="top", ha="right", fontsize=8, color="#555")
            ax.axvline(lens.f, color="#c1121f", lw=2)
            ax.text(lens.f, min(cs), f" fit f = {lens.f:.0f} px", color="#c1121f", fontsize=9, va="bottom")
            ax.set_xlabel("focal length f (px per radian), equidistant lens")
            ax.set_ylabel("line error (px RMS)")
            ax.set_title("Which f makes trunks and the tree line straight?")
            fig.tight_layout()
            fig.savefig(os.path.join(a.report_dir, "lens_fscan.png"), dpi=130)
        except Exception as e:  # plotting is optional
            print("plot skipped:", e)

    # 4. usable radius from the housing border
    grays = []
    for e in events(a.data)[::2]:
        cap = cv2.VideoCapture(os.path.join(a.data, e["video"]))
        ok, f = cap.read()
        if ok:
            grays.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    if grays:
        lens.R = round(find_usable_radius(grays, lens), 1)
    lens.meta = dict(rep.get("method") and {"method": rep["method"]}, n_lines=len(lines),
                     rms_px=rep.get("fit", {}).get("rms_after_px"), f_std_px=rep.get("fit", {}).get("params_std", {}).get("f"))
    lens.save(a.out)
    rep["lens"] = lens.to_dict()
    json.dump(rep, open(os.path.join(a.report_dir, "lens_report.json"), "w"), indent=1)
    print(json.dumps({k: rep[k] for k in rep if k not in ("f_scan", "per_line_rms_px")}, indent=1))

    # 5. undistorted views for the video (fisheye left, straightened right)
    lines_all = json.load(open(a.lines))["lines"]
    for p in sorted(os.listdir(a.frames)) if os.path.isdir(a.frames) else []:
        if not p.endswith("_background.jpg"):
            continue
        cam = p.replace("_background.jpg", "")
        img = cv2.imread(os.path.join(a.frames, p))
        mx, my = perspective_maps(lens, out_w=1920, out_h=1080, hfov_deg=100)
        und = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        left = img.copy()
        for l in lines_all:
            if l["camera"] != cam:
                continue
            P = np.asarray(l["points"])
            cv2.polylines(left, [P.astype(np.int32)], False, (0, 255, 255), 3)
            # same points in the straightened view
            d = lens.pixel_to_ray(P[:, 0], P[:, 1])
            fp = 960 / math.tan(math.radians(50))
            q = np.c_[960 + fp * d[:, 0] / d[:, 2], 540 + fp * d[:, 1] / d[:, 2]]
            cv2.polylines(und, [q.astype(np.int32)], False, (0, 255, 255), 3)
        both = np.hstack([cv2.resize(left, (960, 540)), cv2.resize(und, (960, 540))])
        cv2.putText(both, "fisheye (camera)", (20, 40), 0, 1.0, (255, 255, 255), 2)
        cv2.putText(both, f"straightened, f = {lens.f:.0f} px", (980, 40), 0, 1.0, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(a.report_dir, f"undistort_{cam}.jpg"), both)


if __name__ == "__main__":
    main()
