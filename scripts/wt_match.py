"""Step 5 - end-to-end score of run_pipeline.py output (real detector) vs WILDTRACK truth.

    python scripts/wt_match.py --tracks wt_c1/tracks.csv --val wt_c1/val_map.csv \
        --true_cam wt_c1/true_camera_map.json --out wt_c1/e2e

Per video frame, predictions are matched to true positions (greedy, nearest first,
gate 2 m). Reports position error vs distance, recall/precision, and speed/heading
error of tracks against ground-truth velocity (central differences, 2 fps).
"""
import argparse, csv, json, math, os, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--tracks", required=True); ap.add_argument("--val", required=True)
ap.add_argument("--true_cam", required=True); ap.add_argument("--out", default="e2e")
ap.add_argument("--gate", type=float, default=2.0); ap.add_argument("--fps", type=float, default=2.0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
tc = json.load(open(a.true_cam))

gt = defaultdict(list)       # vid_idx -> [(person, E, N)]
pos = {}                     # (person, vid_idx) -> (E, N)
for r in csv.DictReader(open(a.val)):
    vi, p = int(r["vid_idx"]), int(r["person"])
    e, n = float(r["true_E"]), float(r["true_N"])
    gt[vi].append((p, e, n)); pos[(p, vi)] = (e, n)
pred = defaultdict(list)
for r in csv.DictReader(open(a.tracks)):
    pred[int(r["frame"])].append(r)


def gt_vel(p, vi):
    if (p, vi - 1) in pos and (p, vi + 1) in pos:
        (e0, n0), (e1, n1) = pos[(p, vi - 1)], pos[(p, vi + 1)]
        ve, vn = (e1 - e0) * a.fps / 2, (n1 - n0) * a.fps / 2
        return math.hypot(ve, vn), math.degrees(math.atan2(ve, vn)) % 360
    return None


errs, dists, spd, hdg = [], [], [], []
n_gt = n_pred = n_match = 0
for vi in sorted(set(gt) | set(pred)):
    G, Pr = gt.get(vi, []), pred.get(vi, [])
    n_gt += len(G); n_pred += len(Pr)
    cand = sorted((math.hypot(float(r["E"]) - g[1], float(r["N"]) - g[2]), i, j)
                  for i, r in enumerate(Pr) for j, g in enumerate(G))
    ui, uj = set(), set()
    for d, i, j in cand:
        if d > a.gate or i in ui or j in uj:
            continue
        ui.add(i); uj.add(j); n_match += 1
        errs.append(d); dists.append(math.hypot(G[j][1] - tc["E"], G[j][2] - tc["N"]))
        v = gt_vel(G[j][0], vi); r = Pr[i]
        if v and v[0] > 0.5 and r.get("speed_mps"):
            spd.append(float(r["speed_mps"]) - v[0])
            hdg.append(((float(r["heading_deg"]) - v[1] + 180) % 360) - 180)

errs, dists = np.array(errs), np.array(dists)
bins = [0, 5, 10, 15, 20, 30, 50]
by = {f"{lo}-{hi} m": [float(np.median(errs[(dists >= lo) & (dists < hi)])) if ((dists >= lo) & (dists < hi)).any() else None,
                        int(((dists >= lo) & (dists < hi)).sum())] for lo, hi in zip(bins[:-1], bins[1:])}
summ = dict(recall=n_match / max(n_gt, 1), precision=n_match / max(n_pred, 1),
            median_err_m=float(np.median(errs)) if len(errs) else None,
            p90_err_m=float(np.percentile(errs, 90)) if len(errs) else None,
            err_by_distance_median_n=by,
            speed_err_median_abs_mps=float(np.median(np.abs(spd))) if spd else None,
            heading_err_median_abs_deg=float(np.median(np.abs(hdg))) if hdg else None,
            note=f"matches gated at {a.gate} m - errors above the gate count as misses")
json.dump(summ, open(os.path.join(a.out, "e2e_summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
if len(errs):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(dists, errs, s=6, alpha=.35, color="#257de0", label="matched detections")
    mids = [(lo + hi) / 2 for lo, hi in zip(bins[:-1], bins[1:])]
    med = [by[f"{lo}-{hi} m"][0] for lo, hi in zip(bins[:-1], bins[1:])]
    ax.plot([m for m, v in zip(mids, med) if v is not None], [v for v in med if v is not None], "-o",
            color="#f47230", lw=2, label="median per distance bin")
    ax.set_xlabel("Distance from camera (m)"); ax.set_ylabel("Position error (m)")
    ax.set_title("WILDTRACK (real): detector → map error vs distance", fontsize=10)
    ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "e2e_error_vs_distance.png"), dpi=150)
