"""Fit one camera's pose -> calib/<camera>.json (+ leave-one-out and an overlay image).

    # with B's landmarks (>= 4 ground points; best): full pose + leave-one-out
    python scripts/fit_pose.py --camera EDGE-001-000068 --landmarks calib/EDGE-001-000068_landmarks.csv
    # without landmarks: tilt + roll from the traced trunks / horizon, height from --height
    # (or from the deer: scripts/deer_ruler.py --apply), heading + position as recorded
    python scripts/fit_pose.py --camera EDGE-001-000068

Options: --refine_lens (also fit f with the landmarks), --fix height=2.1 (hold values),
--free heading tilt roll height de dn (what to fit), --pos_bound 15 (forest: weaker GPS).
Outputs: calib/<camera>.json, results/geometry/<camera>_pose.json, <camera>_overlay.jpg
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geometry.camera import POSE_KEYS
from geometry.fit import fit_pose, leave_one_out
from geometry.io import load_camera, load_lens, prior_camera, read_landmarks, read_lines


def bands(rows, key="err_m"):
    out = {}
    for lo, hi in ((0, 10), (10, 25), (25, 50), (50, 1e9)):
        e = [r[key] for r in rows if r.get(key) is not None and lo <= r["dist_m"] < hi]
        if e:
            out[f"{lo}-{hi if hi < 1e9 else 'inf'} m"] = dict(n=len(e), median_m=round(float(np.median(e)), 2),
                                                             max_m=round(float(np.max(e)), 2))
    return out


def overlay(cam, img, landmarks=(), lines=(), rings=(5, 10, 25, 50, 100)):
    out = img.copy()
    for r in rings:
        u, v = cam.ground_ring_pixels(r)
        ok = np.isfinite(u)
        pts = np.c_[u, v]
        # draw contiguous visible runs
        run = []
        for p, k in zip(pts, ok):
            if k:
                run.append(p)
            elif len(run) > 1:
                cv2.polylines(out, [np.int32(run)], False, (0, 200, 255), 2); run = []
            else:
                run = []
        if len(run) > 1:
            cv2.polylines(out, [np.int32(run)], False, (0, 200, 255), 2)
        j = np.where(ok)[0]
        if len(j):
            m = j[np.argmin(np.abs(u[j] - cam.lens.cx))]
            cv2.putText(out, f"{r} m", (int(u[m]) + 6, int(v[m]) - 6), 0, 0.8, (0, 200, 255), 2)
    hu, hv = cam.horizon_pixels()
    if len(hu) > 1:
        cv2.polylines(out, [np.int32(np.c_[hu, hv])], False, (255, 0, 255), 2)
        cv2.putText(out, "horizon", (int(hu[0]) + 5, int(hv[0]) - 8), 0, 0.7, (255, 0, 255), 2)
    for l in lines:
        cv2.polylines(out, [np.int32(l["points"])], False, (0, 255, 255), 1)
    if landmarks:
        lat = np.array([float(l["lat"]) for l in landmarks]); lon = np.array([float(l["lon"]) for l in landmarks])
        pu, pv = cam.latlon_to_pixel(lat, lon, np.array([float(l.get("z") or 0) for l in landmarks]))
        for l, a, b in zip(landmarks, pu, pv):
            p = (int(float(l["u"])), int(float(l["v"])))
            cv2.circle(out, p, 7, (0, 255, 0), 2)
            if np.isfinite(a):
                cv2.line(out, p, (int(a), int(b)), (0, 0, 255), 2)
                cv2.drawMarker(out, (int(a), int(b)), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)
            cv2.putText(out, l.get("name", ""), (p[0] + 8, p[1] + 18), 0, 0.55, (0, 255, 0), 2)
    cv2.putText(out, f"{cam.name}: h {cam.height:.2f} m, tilt {cam.tilt:.1f}, roll {cam.roll:.1f}, heading {cam.heading:.1f}",
                (30, 1050), 0, 0.8, (255, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True)
    ap.add_argument("--landmarks", help="calib/<camera>_landmarks.csv (name,u,v,lat,lon[,kind][,z])")
    ap.add_argument("--lines", default="calib/lines.json")
    ap.add_argument("--no_lines", action="store_true", help="ignore traced trunks / horizon")
    ap.add_argument("--max_snap_rms", type=float, default=2.0, help="skip traced lines whose snap was noisier (px)")
    ap.add_argument("--calib", default="calib")
    ap.add_argument("--report_dir", default="results/geometry")
    ap.add_argument("--free", nargs="+", help=f"subset of {POSE_KEYS} (default: all with landmarks, tilt roll without)")
    ap.add_argument("--fix", nargs="*", default=[], help="hold values, e.g. height=2.1 heading=92")
    ap.add_argument("--height", type=float, help="camera height when it is not fitted (default: current calib, else 2.0)")
    ap.add_argument("--refine_lens", action="store_true", help="also fit the focal length (needs >= 6 landmarks)")
    ap.add_argument("--pos_bound", type=float, default=10.0)
    ap.add_argument("--heading_bound", type=float, default=15.0)
    ap.add_argument("--frame", help="image for the overlay (default data/flox_frames/<camera>_background.jpg)")
    a = ap.parse_args()
    os.makedirs(a.report_dir, exist_ok=True)

    lens = load_lens(a.calib)
    current = load_camera(a.camera, a.calib, lens)
    cam0 = prior_camera(a.camera, lens)
    cam0.height = a.height or (current.height if current.meta.get("fitted") else 2.0)
    cam0.tilt, cam0.roll = current.tilt, current.roll
    fixed = dict(kv.split("=") for kv in a.fix)
    for k, v in fixed.items():
        setattr(cam0, k, float(v))

    lms = read_landmarks(a.landmarks) if a.landmarks and os.path.exists(a.landmarks) else []
    lines = [] if a.no_lines or not os.path.exists(a.lines) else read_lines(a.lines, a.camera)
    lines = [l for l in lines if (l.get("snap_rms_px") or 0) <= a.max_snap_rms]
    n_ground = sum((l.get("kind") or "ground") == "ground" for l in lms)
    if a.free:
        free = a.free
    elif n_ground >= 4:
        free = list(POSE_KEYS)
    elif n_ground >= 2:
        free = ["heading", "tilt", "roll", "de", "dn"]
    elif lines:
        free = ["tilt", "roll"]
    else:
        sys.exit("nothing to fit: give --landmarks or trace lines (scripts/trace_lines.py)")
    free = [k for k in free if k not in fixed]
    if a.refine_lens:
        free += ["f"]
    priors = dict(pos_bound=a.pos_bound, heading_bound=a.heading_bound)

    cam, rep = fit_pose(cam0, lms, lines, free=free, priors=priors)
    method = ("landmarks" if n_ground >= 2 else "") + ("+" if n_ground >= 2 and lines else "") + ("lines" if lines else "")
    rep["method"] = method
    rep["held"] = {k: round(float(getattr(cam, k)), 3) for k in POSE_KEYS if k not in free}
    if n_ground >= 4:
        loo = leave_one_out(cam0, lms, lines, free=[k for k in free if k != "f"], priors=priors)
        rep["leave_one_out"] = loo
        rep["leave_one_out_by_band"] = bands(loo)
        errs = [r["err_m"] for r in loo if r["err_m"] is not None]
        rep["leave_one_out_median_m"] = round(float(np.median(errs)), 2) if errs else None
    # horizon check: where does the fitted pose put the horizon, vs the traced tree line?
    hz = [l for l in lines if l["kind"] == "horizon"]
    if hz:
        from geometry.fit import line_residuals
        up = cam.R.T @ np.array([0.0, 0.0, 1.0])
        r = np.concatenate([line_residuals(cam.lens, l, up, cam.height) for l in hz])
        rep["horizon_check_px"] = dict(median=round(float(np.median(r)), 2), rms=round(float(np.sqrt(np.mean(r**2))), 2))
    cam.meta = dict(fitted=True, method=method, fit=rep,
                    note="heading and position are the recorded values" if "heading" not in free else "")
    if "f" in free:
        # the lens is shared: save the refined f and say that the other cameras need a refit
        cam.lens.meta = dict(cam.lens.meta, refined_with_landmarks_of=a.camera, f_before=round(lens.f, 1))
        cam.lens.save(os.path.join(a.calib, "lens.json"))
        print(f"lens f {lens.f:.1f} -> {cam.lens.f:.1f} px saved to calib/lens.json; refit the other cameras")
    cam.save(os.path.join(a.calib, f"{a.camera}.json"))
    json.dump(rep, open(os.path.join(a.report_dir, f"{a.camera}_pose.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("landmarks", "leave_one_out")}, indent=1))

    frame = a.frame or os.path.join("data", "flox_frames", f"{a.camera}_background.jpg")
    if os.path.exists(frame):
        cv2.imwrite(os.path.join(a.report_dir, f"{a.camera}_overlay.jpg"), overlay(cam, cv2.imread(frame), lms, lines))


if __name__ == "__main__":
    main()
