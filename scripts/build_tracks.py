"""Link cleaned boxes into tracks -> results/tracks.csv (clip, track id, frame, foot u/v, score, ...).

    # pixels only (works before the geometry exists)
    python scripts/build_tracks.py --boxes results/boxes_clean.csv --out results/tracks.csv
    # + map positions, speed and heading once pixel_to_latlon exists
    python scripts/build_tracks.py --boxes results/boxes_clean.csv --data data/flox_challenge_a_pixel_to_gps \
        --geo geo.py --out results/tracks.csv

Linking, per clip, frame by frame: optimal one-to-one matching (Hungarian,
scipy.optimize.linear_sum_assignment) on the distance between the predicted and the new
foot point. Gates: in pixels, at most max(--gate_px, 2.5 x box height) per 0.5 s; with
--geo also at most --gate_m (3 m) per 0.5 s on the ground. Boxes arrive only every 3-4
frames, so gates scale with the time gap. Tracks with fewer than --min_len boxes are dropped.
Speed and heading: positions smoothed over 3 boxes, then change between consecutive boxes / time.
Ground coordinates: metres east/north of the camera, SWEREF 99 TM (EPSG:3006).
"""
import argparse, csv, json, math, os, sys
from collections import defaultdict
import itertools
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
try:
    from scipy.optimize import linear_sum_assignment
except ImportError:                       # exact fallback without scipy (fine for a handful of animals per frame)
    def linear_sum_assignment(C):
        C = np.asarray(C); n, m = C.shape
        if n > m:
            c, r = linear_sum_assignment(C.T); return r, c
        if m > 9:                         # too many for brute force: greedy
            rows, cols, used = [], [], set()
            for i, j in sorted(((i, j) for i in range(n) for j in range(m)), key=lambda ij: C[ij]):
                if i not in rows and j not in used:
                    rows.append(i); cols.append(j); used.add(j)
            return np.array(rows), np.array(cols)
        best = min(itertools.permutations(range(m), n), key=lambda p: sum(C[i, p[i]] for i in range(n)))
        return np.arange(n), np.array(best)

ap = argparse.ArgumentParser()
ap.add_argument("--boxes", required=True); ap.add_argument("--out", default="results/tracks.csv")
ap.add_argument("--data", help="Flox folder (camera positions), needed with --geo")
ap.add_argument("--geo", help="geo.py with pixel_to_latlon(camera, u, v) (and optionally camera_latlon(camera))")
ap.add_argument("--gate_px", type=float, default=60); ap.add_argument("--gate_m", type=float, default=3.0)
ap.add_argument("--max_gap_s", type=float, default=4.0); ap.add_argument("--min_len", type=int, default=3)
a = ap.parse_args()

rows = list(csv.DictReader(open(a.boxes)))
for r in rows:
    for k in ("frame_index",):
        r[k] = int(r[k])
    for k in ("t_s", "foot_u", "foot_v", "h_px", "score", "x1", "y1", "x2", "y2"):
        r[k] = float(r[k])

mapper, cam_xy = None, {}
if a.geo:
    from tracking.mapper import get_mapper, camera_positions
    from tracking.geo import wgs84_to_crs
    mapper = get_mapper(a.geo)
    for cam, (la, lo) in camera_positions(a.geo, a.data).items():
        cam_xy[cam] = np.array(wgs84_to_crs(la, lo, "EPSG:3006"))
    for r in rows:
        lat, lon = mapper(r["camera"], r["foot_u"], r["foot_v"])
        r["lat"], r["lon"] = lat, lon
        if np.isfinite(lat):
            E, N = wgs84_to_crs(lat, lon, "EPSG:3006")
            r["east_m"], r["north_m"] = E - cam_xy[r["camera"]][0], N - cam_xy[r["camera"]][1]
        else:
            r["east_m"] = r["north_m"] = float("nan")

out, n_tracks = [], 0
by_clip = defaultdict(list)
for r in rows:
    by_clip[r["event_id"]].append(r)
for eid, rs in by_clip.items():
    frames = defaultdict(list)
    for r in rs:
        frames[r["frame_index"]].append(r)
    tracks = []                                     # dict(id, boxes=[rows], vel_px)
    for fi in sorted(frames):
        dets = frames[fi]
        live = [t for t in tracks if fi / 2 - t["boxes"][-1]["t_s"] <= a.max_gap_s]
        C = np.full((len(live), len(dets)), 1e6)
        for i, t in enumerate(live):
            last = t["boxes"][-1]; dt = fi / 2 - last["t_s"]
            pu, pv = last["foot_u"] + t["vel"][0] * dt, last["foot_v"] + t["vel"][1] * dt
            scale = math.sqrt(max(dt, 0.5) / 0.5)
            for j, d in enumerate(dets):
                dpx = math.hypot(d["foot_u"] - pu, d["foot_v"] - pv)
                ok = dpx <= max(a.gate_px, 2.5 * max(d["h_px"], last["h_px"])) * scale
                if ok and mapper is not None and np.isfinite(d.get("east_m", np.nan)) and np.isfinite(last.get("east_m", np.nan)):
                    dm = math.hypot(d["east_m"] - last["east_m"], d["north_m"] - last["north_m"])
                    ok = dm <= a.gate_m * max(dt, 0.5) / 0.5
                if ok:
                    C[i, j] = dpx / max(d["h_px"], 10)      # size-normalised: small far deer are not over-linked
        used = set()
        if C.size:
            ri, ci = linear_sum_assignment(C)
            for i, j in zip(ri, ci):
                if C[i, j] < 1e6:
                    t, d = live[i], dets[j]; last = t["boxes"][-1]; dt = max(d["t_s"] - last["t_s"], 0.5)
                    v_new = ((d["foot_u"] - last["foot_u"]) / dt, (d["foot_v"] - last["foot_v"]) / dt)
                    t["vel"] = (0.5 * t["vel"][0] + 0.5 * v_new[0], 0.5 * t["vel"][1] + 0.5 * v_new[1])
                    t["boxes"].append(d); used.add(j)
        for j, d in enumerate(dets):
            if j not in used:
                n_tracks += 1
                tracks.append(dict(id=f"{eid[:8]}_t{n_tracks}", boxes=[d], vel=(0.0, 0.0)))
    for t in tracks:
        if len(t["boxes"]) < a.min_len:
            continue
        bs = t["boxes"]
        if mapper is not None:                       # smoothed ground positions -> speed, heading
            E = np.array([b["east_m"] for b in bs]); N = np.array([b["north_m"] for b in bs]); T = np.array([b["t_s"] for b in bs])
            k = np.ones(3) / 3
            Es = np.convolve(np.pad(E, 1, mode="edge"), k, "valid"); Ns = np.convolve(np.pad(N, 1, mode="edge"), k, "valid")
        for i, b in enumerate(bs):
            row = dict(event_id=b["event_id"], camera=b["camera"], track_id=t["id"], frame_index=b["frame_index"],
                       t_s=b["t_s"], foot_u=b["foot_u"], foot_v=b["foot_v"], h_px=b["h_px"], score=b["score"],
                       night=b["night"], static=b.get("static", ""))
            if mapper is not None:
                j0, j1 = max(i - 1, 0), min(i + 1, len(bs) - 1)
                dt = T[j1] - T[j0]
                if dt > 0 and np.all(np.isfinite([Es[j0], Es[j1], Ns[j0], Ns[j1]])):
                    ve, vn = (Es[j1] - Es[j0]) / dt, (Ns[j1] - Ns[j0]) / dt
                    spd, hdg = math.hypot(ve, vn), math.degrees(math.atan2(ve, vn)) % 360
                else:
                    spd = hdg = float("nan")
                row.update(lat=b["lat"], lon=b["lon"], east_m=round(b["east_m"], 2), north_m=round(b["north_m"], 2),
                           dist_m=round(math.hypot(b["east_m"], b["north_m"]), 2),
                           speed_mps=round(spd, 2), heading_deg=round(hdg, 0))
            out.append(row)

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
with open(a.out, "w", newline="") as f:
    keys = list(out[0].keys()) if out else ["event_id"]
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(out)
tr = defaultdict(int)
for r in out:
    tr[r["track_id"]] += 1
per_clip = defaultdict(int)
for t in tr:
    per_clip[t.split("_")[0]] += 1
print(f"{len(tr)} tracks, {len(out)} boxes in tracks (of {len(rows)}) -> {a.out}")
print("tracks per clip:", dict(per_clip))
