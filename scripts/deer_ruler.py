"""Deer as the ruler: camera height (and tilt) from the deer boxes themselves.

A deer is about the same size wherever it stands. For each box, the foot point gives a ground
distance and the box height then implies an animal height; with the right camera height and
tilt, every box implies the same animal height. Three fits:
  A. height only, tilt/roll held from the lines (trunks / horizon)
  B. height AND tilt from the deer alone
  C. tilt only, height held at Flox's recommended 2.0 m (fallback when few deer)
Trunks and the horizon give the tilt against GRAVITY; the deer give it against the GROUND
they stand on. Flat-ground mapping needs the second, and the difference is the ground slope.
The absolute height scales with the assumed animal height (h ~ H_animal); say so.

    python scripts/deer_ruler.py --camera EDGE-001-000068 --animal_height 0.9 [--apply [--use auto|A|B|C]]
--apply writes the chosen fit into calib/<camera>.json. auto = B when its tilt is well
determined (std < 1 deg, height not at a limit), else C.
Outputs: results/geometry/<camera>_ruler.json, <camera>_ruler.png
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geometry.fit import deer_height_estimates, fit_deer_ruler
from geometry.io import DATA, deer_boxes, load_camera, load_lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True)
    ap.add_argument("--animal_height", type=float, default=0.9,
                    help="typical box height of the animal in metres (box includes the head; roe deer ~0.9 m "
                         "mixing head-up ~1.05 and grazing ~0.75)")
    ap.add_argument("--min_score", type=float, default=0.6)
    ap.add_argument("--min_h_px", type=float, default=12, help="skip tiny boxes (far deer: a pixel is a lot)")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--calib", default="calib")
    ap.add_argument("--report_dir", default="results/geometry")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--use", default="auto", choices=["auto", "A", "B", "C"])
    ap.add_argument("--fallback_height", type=float, default=2.0, help="fit C: Flox recommends 6-8 ft")
    a = ap.parse_args()
    os.makedirs(a.report_dir, exist_ok=True)

    lens = load_lens(a.calib)
    cam = load_camera(a.camera, a.calib, lens)
    if "tilt_gravity_deg" in cam.meta:          # re-run: start again from the tilt the lines gave
        cam.tilt = float(cam.meta["tilt_gravity_deg"])
    rows = deer_boxes(a.camera, a.data, min_score=a.min_score, min_h_px=a.min_h_px, lens=lens)
    if len(rows) < 10:
        sys.exit(f"only {len(rows)} usable boxes for {a.camera}")
    B = np.array([r[2:5] for r in rows])
    rep = dict(camera=a.camera, n_boxes=len(rows), animal_height_m=a.animal_height,
               start_pose=dict(height=cam.height, tilt=cam.tilt, roll=cam.roll, from_calib=bool(cam.meta.get("fitted"))))
    camA, repA = fit_deer_ruler(cam, B, a.animal_height, free=("height",))
    camB, repB = fit_deer_ruler(cam, B, a.animal_height, free=("height", "tilt"))
    camC, repC = fit_deer_ruler(cam.with_pose(height=a.fallback_height), B, a.animal_height, free=("tilt",))
    rep["A_height_only"] = repA
    rep["C_tilt_only_fixed_height"] = repC
    rep["B_height_and_tilt"] = repB
    rep["tilt_lines_deg"] = round(cam.tilt, 2)
    rep["tilt_deer_deg"] = round(camB.tilt, 2)
    rep["tilt_agreement_deg"] = round(camB.tilt - cam.tilt, 2)
    rep["height_A_m"] = round(camA.height, 3)
    rep["height_B_m"] = round(camB.height, 3)
    json.dump(rep, open(os.path.join(a.report_dir, f"{a.camera}_ruler.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if not isinstance(v, dict) or k == "start_pose"}, indent=1))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for c, lab, col in ((cam.with_pose(height=camA.height), f"tilt from lines {cam.tilt:.1f}°, h {camA.height:.2f} m", "#2a6f97"),
                            (camB, f"deer only: tilt {camB.tilt:.1f}°, h {camB.height:.2f} m", "#c1121f")):
            Hest, d = deer_height_estimates(c, B)
            ax.scatter(d, Hest, s=9, alpha=0.5, color=col, label=lab)
        ax.axhline(a.animal_height, color="#555", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("distance from the camera (m), from the foot point")
        ax.set_ylabel("implied animal height (m)")
        ax.set_ylim(0, 2.5)
        ax.set_title(f"{a.camera}: the deer as a ruler (flat = consistent)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(a.report_dir, f"{a.camera}_ruler.png"), dpi=130)
    except Exception as e:
        print("plot skipped:", e)

    lo, hi = 0.3, 3.0
    B_ok = repB["pose_std"].get("tilt", 99) < 1.0 and lo + 0.01 < camB.height < hi - 0.01
    use = a.use if a.use != "auto" else ("B" if B_ok else "C")
    rep["recommended"] = use
    # sensitivity to the animal-height assumption (fits A and B: camera height ~ animal height)
    h_use = {"A": camA, "B": camB, "C": camC}[use].height
    if use != "C":
        rep["height_if_animal_0.75m"] = round(float(h_use) * 0.75 / a.animal_height, 2)
        rep["height_if_animal_1.05m"] = round(float(h_use) * 1.05 / a.animal_height, 2)
    json.dump(rep, open(os.path.join(a.report_dir, f"{a.camera}_ruler.json"), "w"), indent=1)
    print("recommended fit:", use, {k: v for k, v in rep.items() if k.startswith("height_if")})
    if a.apply:
        path = os.path.join(a.calib, f"{a.camera}.json")
        chosen, crep = {"A": (camA, repA), "B": (camB, repB), "C": (camC, repC)}[use]
        tilt_gravity = cam.tilt
        cam.height, cam.tilt = chosen.height, chosen.tilt
        base = (cam.meta.get("method") or "prior").split("+deer")[0]
        cam.meta = dict(cam.meta, fitted=True, method=f"{base}+deer_{use}",
                        pose_std=dict(crep["pose_std"]),
                        tilt_gravity_deg=round(tilt_gravity, 2),
                        ground_slope_deg=round(cam.tilt - tilt_gravity, 2) if use != "A" else 0.0,
                        deer_ruler=dict(fit=use, height_m=round(chosen.height, 3), tilt_deg=round(chosen.tilt, 3),
                                        animal_height_m=a.animal_height, n_boxes=len(rows)))
        cam.save(path)
        print(f"fit {use}: height {cam.height:.2f} m, tilt {cam.tilt:.2f} deg written to {path}")


if __name__ == "__main__":
    main()
