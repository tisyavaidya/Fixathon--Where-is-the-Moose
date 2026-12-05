"""Paired-camera check: a real accuracy number for ANIMALS (team plan, validation 1).

Each pilot site has a 52 deg and a 100 deg camera side by side. When both photograph
the same animal at the same moment, each maps it independently; the distance
between the two dots measures how well the method places real animals.

    python scripts/paired_check.py --a results/<cam52> --b results/<cam100> --max_dt 2 --out results/<cam52>

Rules: same species, timestamps within --max_dt s, exactly ONE reliable animal in each
image (otherwise we cannot tell which box is which - skipped, not guessed).
The gap combines both cameras' errors (if independent and similar, one camera's
error is about gap / sqrt(2)). Reported by distance band from camera A.
"""
import argparse, bisect, csv, json, os, sys
from collections import defaultdict
from datetime import datetime
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geocam.geo import wgs84_to_crs

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True, help="results folder of the 52 deg camera")
ap.add_argument("--b", required=True, help="results folder of the 100 deg camera")
ap.add_argument("--max_dt", type=float, default=2.0); ap.add_argument("--out", default=None)
a = ap.parse_args()
out = a.out or a.a


def ts(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def load(folder):
    per_img = defaultdict(list)
    with open(os.path.join(folder, "animals.csv"), newline="") as f:
        for r in csv.DictReader(f):
            r["t"] = ts(r["timestamp"])           # parse once
            if r["reliable"] == "True" and r["t"] is not None:
                per_img[r["image_id"]].append(r)
    singles = [rs[0] for rs in per_img.values() if len(rs) == 1]
    return singles, sum(len(rs) > 1 for rs in per_img.values())


A, a_multi = load(a.a); B, b_multi = load(a.b)
B_sorted = sorted(B, key=lambda r: r["t"])
B_t = [r["t"] for r in B_sorted]
pairs, used = [], set()
for ra in sorted(A, key=lambda r: r["t"]):
    t = ra["t"]
    lo, hi = bisect.bisect_left(B_t, t - a.max_dt), bisect.bisect_right(B_t, t + a.max_dt)   # time window only
    cands = [rb for rb in B_sorted[lo:hi] if rb["image_id"] not in used and rb["species"] == ra["species"]]
    if not cands:
        continue
    rb = min(cands, key=lambda r: abs(r["t"] - t))      # nearest in TIME, never in space
    used.add(rb["image_id"])
    ua = np.array(wgs84_to_crs(float(ra["lat"]), float(ra["lon"]), "EPSG:32631"))
    ub = np.array(wgs84_to_crs(float(rb["lat"]), float(rb["lon"]), "EPSG:32631"))
    pairs.append(dict(image_a=ra["image_id"], image_b=rb["image_id"], species=ra["species"],
                      dt_s=round(rb["t"] - t, 2), dist_a_m=float(ra["dist_m"]), dist_b_m=float(rb["dist_m"]),
                      band=ra.get("dist_band", ""), gap_m=round(float(np.linalg.norm(ua - ub)), 2)))

with open(os.path.join(out, "paired.csv"), "w", newline="") as f:
    if pairs:
        w = csv.DictWriter(f, fieldnames=list(pairs[0])); w.writeheader(); w.writerows(pairs)
bands = defaultdict(list)
for p in pairs:
    bands[p["band"]].append(p["gap_m"])
summ = dict(n_pairs=len(pairs), median_gap_m=float(np.median([p["gap_m"] for p in pairs])) if pairs else None,
            gap_by_band_median_n={k: [round(float(np.median(v)), 2), len(v)] for k, v in sorted(bands.items())},
            skipped_multi_animal_images=dict(a=a_multi, b=b_multi), max_dt_s=a.max_dt,
            note="gap = distance between the two cameras' dots for the same animal; combines both cameras' errors")
json.dump(summ, open(os.path.join(out, "paired_summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
