"""Data for the Flox app (Sättra Gård edge cameras), kept free of Streamlit so it can be tested.

Who makes what (team plan); every input except the Flox folder is optional and the app says what is missing:
  data/flox_challenge_a_pixel_to_gps/          Flox: events.jsonl, cameras.json, videos/, detections/
  results/boxes_clean.csv, boxes_dropped.csv   B: cleaned boxes (else the raw Flox boxes are shown)
  results/tracks.csv                           B: tracks (pixels; + lat/lon, east_m/north_m, speed, heading with --geo)
  results/uncertainty/ellipses.geojson         B: 90 % regions per foot point
  results/uncertainty/summary.json             B: region size per distance band
  geo.py                                       geometry: pixel_to_latlon(camera, u, v) -> (lat, lon), nan above
                                               the horizon; optional camera_latlon(camera) = fitted position
  calib/lens.json                              geometry: image circle cx, cy, R (px) and f
  results/accuracy.json                        geometry: headline accuracy numbers (any flat JSON)
  data/roads.geojson                           C: OpenStreetMap roads (scripts/fetch_roads.py)

Contract: pixels in the 1920x1080 frame, foot point = bottom-centre of the box, time = frame_index / 2 s,
ground = metres east/north of the camera in SWEREF 99 TM (EPSG:3006), rows keyed by event_id + frame_index.
"""
from __future__ import annotations
import csv, glob, importlib.util, json, math, os, sys
from collections import defaultdict
import numpy as np
import cv2
from .geo import wgs84_to_crs, crs_to_wgs84

W, H, FPS = 1920, 1080, 2.0
SWEREF = "EPSG:3006"
MAX_GAP_FRAMES = 8          # a track stays on screen up to 4 s after its last box (B links across gaps up to 4 s)
ALERT_M, APPROACH_MPS = 50.0, 0.2
DETER_M, DETER_MPS = 75.0, 0.1                 # alarm call (deterrent): walking towards a road within 75 m
BANDS = [(0, 10, "<10 m"), (10, 25, "10–25 m"), (25, 50, "25–50 m"), (50, math.inf, ">50 m")]
PALETTE = ["#e8833a", "#3f8fc0", "#d9607a", "#4f9a55", "#e0b43a", "#8a6fd0", "#2f9a94", "#b8643a"]   # apricot, sky, rose, leaf, butter, lavender, pond, terracotta


def band(d):
    if d is None or not math.isfinite(d):
        return ""
    return next(name for lo, hi, name in BANDS if lo <= d < hi)


def bgr(hex_color):
    h = hex_color.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _csv(path):
    if not path or not os.path.exists(path) or not os.path.getsize(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _json(path, default=None):
    if not path or not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def load_geometry(paths):
    """First file in `paths` that defines pixel_to_latlon -> (module, path, error). Loaded by path, like B's mapper."""
    errors = []
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"team_geo_{abs(hash(p))}", p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            if hasattr(m, "pixel_to_latlon"):
                return m, p, None
            errors.append(f"{p}: no pixel_to_latlon")
        except Exception as e:                       # a teammate's file that fails must not take the app down
            errors.append(f"{p}: {type(e).__name__}: {e}")
    return None, None, "; ".join(errors) or None


class FloxApp:
    def __init__(self, root, data_dir, results_dir, calib_dir, roads_path, geo_paths):
        self.root, self.data_dir, self.results_dir = root, data_dir, results_dir
        sys.path.insert(0, root)                     # the stand-in imports tracking.geo
        # ---- clips and cameras (Flox)
        self.events = {}
        p = os.path.join(data_dir, "events.jsonl")
        if os.path.exists(p):
            with open(p) as f:
                for line in f:
                    if line.strip():
                        e = json.loads(line); self.events[e["event_id"]] = e
        self.cameras = {c["device_serial"]: c for c in _json(os.path.join(data_dir, "cameras.json"), [])}
        # ---- boxes: B's cleaned boxes, else the raw Flox boxes
        self.boxes_source = "B: results/boxes_clean.csv"
        boxes = _csv(os.path.join(results_dir, "boxes_clean.csv"))
        if not boxes:
            boxes, self.boxes_source = self._raw_boxes(), "raw Flox boxes (B's cleaned boxes not found)"
        self.dropped = _csv(os.path.join(results_dir, "boxes_dropped.csv"))
        self.clean_summary = _json(os.path.join(results_dir, "boxes_clean_summary.json"))
        self.boxes_at = defaultdict(list)            # (event_id, frame) -> rows
        for r in boxes:
            self.boxes_at[(r["event_id"], int(r["frame_index"]))].append(r)
        self.dropped_at = defaultdict(list)
        for r in self.dropped:
            self.dropped_at[(r["event_id"], int(r["frame_index"]))].append(r)
        # ---- geometry (blue), stand-in until it exists
        self.geo, self.geo_path, self.geo_error = load_geometry(geo_paths)
        self.stand_in = bool(self.geo_path and "stand_in" in os.path.basename(self.geo_path))
        self.cam_pos = {}                            # camera -> (lat, lon, E, N): fitted if geo offers it
        for cam, c in self.cameras.items():
            lat, lon, self_fitted = c["camera_lat"], c["camera_lon"], False
            if self.geo is not None and hasattr(self.geo, "camera_latlon"):
                try:
                    lat, lon = (float(v) for v in self.geo.camera_latlon(cam)); self_fitted = True
                except Exception:
                    pass
            E, N = wgs84_to_crs(lat, lon, SWEREF)
            self.cam_pos[cam] = dict(lat=float(lat), lon=float(lon), E=float(E), N=float(N), fitted=self_fitted)
        self.lens = _json(os.path.join(calib_dir, "lens.json"), {}) or {}
        # ---- tracks (B), with positions, distance, speed, heading filled in where B's file has none
        self.tracks_source = "B: results/tracks.csv"
        self.tracks = defaultdict(lambda: defaultdict(list))     # event_id -> track_id -> rows (by frame)
        rows = _csv(os.path.join(results_dir, "tracks.csv"))
        if not rows:
            self.tracks_source = None
        for r in rows:
            r["frame_index"] = int(r["frame_index"])
            for k in ("foot_u", "foot_v", "h_px", "score"):
                r[k] = _num(r.get(k))
            self.tracks[r["event_id"]][r["track_id"]].append(r)
        self.track_of_box = {}                       # (event, frame, foot_u, foot_v) -> track_id
        for eid, trs in self.tracks.items():
            for tid, rs in trs.items():
                rs.sort(key=lambda r: r["frame_index"])
                for r in rs:
                    self._place(r)
                    self.track_of_box[(eid, r["frame_index"], round(r["foot_u"], 1), round(r["foot_v"], 1))] = tid
                self._motion(rs)
        self.track_color = {}
        for eid, trs in self.tracks.items():
            for i, tid in enumerate(sorted(trs, key=lambda t: trs[t][0]["frame_index"])):
                self.track_color[tid] = PALETTE[i % len(PALETTE)]
        # ---- uncertainty (B), accuracy (blue), roads (C)
        self.ellipses = {}
        for f in (_json(os.path.join(results_dir, "uncertainty", "ellipses.geojson"), {}) or {}).get("features", []):
            pr = f["properties"]
            self.ellipses[(pr["event_id"], pr["track_id"], int(pr["frame_index"]))] = f
        self.unc_summary = _json(os.path.join(results_dir, "uncertainty", "summary.json"))
        self.accuracy = _json(os.path.join(results_dir, "accuracy.json"))
        self.roads = self._load_roads(roads_path)
        self._viewsheds = {}

    # ------------------------------------------------------------------ clips
    def _raw_boxes(self):
        out = []
        for e in self.events.values():
            det = _json(os.path.join(self.data_dir, e["detections"]), {}) or {}
            for fr in det.get("frames", []):
                x, y, w, h = fr["bbox"]
                x1, y1, x2, y2 = x * W, y * H, (x + w) * W, (y + h) * H
                out.append(dict(event_id=e["event_id"], camera=e["device_serial"], frame_index=fr["frame_index"],
                                x1=x1, y1=y1, x2=x2, y2=y2, foot_u=(x1 + x2) / 2, foot_v=y2, score=fr["score"]))
        return out

    def clips(self, camera):
        """Clips of one camera, oldest first: dict(event_id, time_local, night, n_boxes, n_tracks)."""
        night = {}
        for (eid, _), rs in self.boxes_at.items():
            if rs and "night" in rs[0]:
                night[eid] = rs[0]["night"] == "True"
        n_boxes = defaultdict(int)
        for (eid, _), rs in self.boxes_at.items():
            n_boxes[eid] += len(rs)
        out = [dict(event_id=eid, time_local=e.get("event_time_local", ""), night=night.get(eid),
                    n_boxes=n_boxes[eid], n_tracks=len(self.tracks.get(eid, {})))
               for eid, e in self.events.items() if e["device_serial"] == camera]
        return sorted(out, key=lambda c: c["time_local"])

    def n_frames(self, event_id):
        return int(self.events.get(event_id, {}).get("clip_frame_count") or 60)

    def frame(self, event_id, i):
        """BGR frame i of the clip, or None if the video is missing."""
        e = self.events.get(event_id)
        if not e:
            return None
        cap = cv2.VideoCapture(os.path.join(self.data_dir, e["video"]))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        cap.release()
        return img if ok else None

    def annotated_frame(self, event_id, i):
        """Frame i with every box at this frame: track colour + id + distance; dropped boxes in grey with the reason."""
        img = self.frame(event_id, i)
        if img is None:
            img = np.full((H, W, 3), 30, np.uint8)
            cv2.putText(img, "video not found", (60, 100), 0, 2, (200, 200, 200), 3)
        for r in self.dropped_at.get((event_id, i), []):
            p1, p2 = (int(_num(r["x1"])), int(_num(r["y1"]))), (int(_num(r["x2"])), int(_num(r["y2"])))
            cv2.rectangle(img, p1, p2, (150, 150, 150), 2)
            cv2.putText(img, f"dropped: {r['reason']}", (p1[0], max(p1[1] - 10, 30)), 0, 0.9, (150, 150, 150), 2)
        taken = []                                   # label rectangles already drawn: stack, never overlap

        def label_at(text, x, y, col):
            (tw, th), _ = cv2.getTextSize(text, 0, 0.9, 2)
            y = max(int(y), th + 8)
            while any(x < bx + bw and bx < x + tw and y - th < by + 4 and by - bh < y + 4 for bx, by, bw, bh in taken):
                y -= th + 8
            taken.append((x, y, tw, th))
            cv2.putText(img, text, (x, y), 0, 0.9, (0, 0, 0), 5)
            cv2.putText(img, text, (x, y), 0, 0.9, col, 2)

        seen = set()
        for r in sorted(self.boxes_at.get((event_id, i), []), key=lambda r: _num(r["foot_u"])):
            x1, y1, x2, y2 = (_num(r[k]) for k in ("x1", "y1", "x2", "y2"))
            fu, fv = _num(r["foot_u"]), _num(r["foot_v"])
            tid = self.track_of_box.get((event_id, i, round(fu, 1), round(fv, 1)))
            seen.add(tid)
            col = bgr(self.track_color[tid]) if tid else (200, 200, 200)
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.circle(img, (int(fu), int(fv)), 5, (0, 0, 255), -1)
            cv2.circle(img, (int(fu), int(fv)), 6, (255, 255, 255), 1)
            label = short(tid) if tid else "no track"
            tr = self.track_row(event_id, tid, i) if tid else None
            if tr is not None and math.isfinite(tr["dist_m"]):
                label += f" {tr['dist_m']:.0f} m"
            label_at(label, int(x1), y1 - 10, col)
        for d in self.deer_at(event_id, i):           # tracked deer without a box in this frame: last foot point
            if d["track_id"] in seen:
                continue
            r, col = d["row"], bgr(d["color"])
            cv2.circle(img, (int(r["foot_u"]), int(r["foot_v"])), 10, col, 2)
            label_at(f"{short(d['track_id'])} ({(i - r['frame_index']) / FPS:.1f} s ago)", int(r["foot_u"]) - 20,
                     r["foot_v"] - 18, col)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # --------------------------------------------------------------- positions
    def _place(self, r):
        """lat/lon, east/north of the camera (m), distance: from B's columns if present, else via geometry."""
        cam = self.cam_pos.get(r["camera"])
        lat, lon = _num(r.get("lat")), _num(r.get("lon"))
        e_m, n_m = _num(r.get("east_m")), _num(r.get("north_m"))
        if not math.isfinite(lat) and math.isfinite(e_m) and cam:
            lat, lon = (float(v) for v in crs_to_wgs84(cam["E"] + e_m, cam["N"] + n_m, SWEREF))
        if not math.isfinite(lat) and self.geo is not None and cam:
            try:
                lat, lon = (float(v) for v in self.geo.pixel_to_latlon(r["camera"], r["foot_u"], r["foot_v"]))
            except Exception:
                lat = lon = float("nan")
        if math.isfinite(lat) and not math.isfinite(e_m) and cam:
            E, N = wgs84_to_crs(lat, lon, SWEREF)
            e_m, n_m = float(E) - cam["E"], float(N) - cam["N"]
        r.update(lat=lat, lon=lon, east_m=e_m, north_m=n_m,
                 dist_m=math.hypot(e_m, n_m) if math.isfinite(e_m) else float("nan"))

    @staticmethod
    def _motion(rs):
        """Speed and heading per row if B's file has none: positions smoothed over 3 boxes, change between
        neighbouring boxes (the same rule as B's build_tracks.py)."""
        if all(math.isfinite(_num(r.get("speed_mps"))) for r in rs):
            for r in rs:
                r["speed_mps"], r["heading_deg"] = _num(r["speed_mps"]), _num(r.get("heading_deg"))
            return
        E = np.array([r["east_m"] for r in rs]); N = np.array([r["north_m"] for r in rs])
        T = np.array([r["frame_index"] / FPS for r in rs])
        k = np.ones(3) / 3
        Es = np.convolve(np.pad(E, 1, mode="edge"), k, "valid"); Ns = np.convolve(np.pad(N, 1, mode="edge"), k, "valid")
        for i, r in enumerate(rs):
            j0, j1 = max(i - 1, 0), min(i + 1, len(rs) - 1)
            dt = T[j1] - T[j0]
            if dt > 0 and np.all(np.isfinite([Es[j0], Es[j1], Ns[j0], Ns[j1]])):
                ve, vn = (Es[j1] - Es[j0]) / dt, (Ns[j1] - Ns[j0]) / dt
                r["speed_mps"], r["heading_deg"] = math.hypot(ve, vn), math.degrees(math.atan2(ve, vn)) % 360
            else:
                r["speed_mps"] = r["heading_deg"] = float("nan")

    def track_row(self, event_id, track_id, i):
        """The track's latest row at or before frame i, if it is at most MAX_GAP_FRAMES old."""
        last = None
        for r in self.tracks.get(event_id, {}).get(track_id, []):
            if r["frame_index"] > i:
                break
            last = r
        return last if last is not None and i - last["frame_index"] <= MAX_GAP_FRAMES else None

    def deer_at(self, event_id, i):
        """Every track on screen at frame i: dict(track_id, row (latest), path (rows so far), seen_now, color)."""
        out = []
        for tid, rs in self.tracks.get(event_id, {}).items():
            r = self.track_row(event_id, tid, i)
            if r is None:
                continue
            out.append(dict(track_id=tid, row=r, path=[q for q in rs if q["frame_index"] <= i],
                            seen_now=r["frame_index"] == i, color=self.track_color[tid],
                            region=self.ellipses.get((event_id, tid, r["frame_index"]))))
        return sorted(out, key=lambda d: d["row"]["dist_m"] if math.isfinite(d["row"]["dist_m"]) else 1e9)

    # ---------------------------------------------------------------- viewshed
    def image_circle(self):
        """(cx, cy, R) in px: from the geometry's lens.json, else the circle seen in the Flox frames (~850 px)."""
        L = self.lens
        R = L.get("R") or L.get("radius") or L.get("r")
        return float(L.get("cx", W / 2)), float(L.get("cy", H / 2)), float(R or 850.0)

    def viewshed(self, camera, ranges=(10, 25, 50), n_spokes=120, n_steps=60, max_m=300.0):
        """Ground the camera watches, as lat/lon polygons per reliable range: the image circle is swept along
        spokes from its centre to its edge; every pixel the geometry maps to the ground counts, and the farthest
        ground point in each 2-degree bearing slice (capped at each range) outlines the polygon. Needs geometry."""
        key = (camera, ranges)
        if key in self._viewsheds:
            return self._viewsheds[key]
        cam = self.cam_pos.get(camera)
        if self.geo is None or cam is None:
            return {}
        cx, cy, R = self.image_circle()
        heading = self.cameras[camera].get("camera_heading_deg", 0)
        far = {}                                     # 2-degree bearing slice -> farthest watched ground (bearing, m)
        for phi in np.linspace(0, 2 * math.pi, n_spokes, endpoint=False):
            for s in np.linspace(0.02, 1.0, n_steps) * R:
                u, v = cx + s * math.cos(phi), cy + s * math.sin(phi)
                if not (0 <= u < W and 0 <= v < H):
                    continue
                try:
                    lat, lon = (float(x) for x in self.geo.pixel_to_latlon(camera, u, v))
                except Exception:
                    continue
                if not math.isfinite(lat):
                    continue
                E, N = wgs84_to_crs(lat, lon, SWEREF)
                de, dn = float(E) - cam["E"], float(N) - cam["N"]
                d = math.hypot(de, dn)
                if 0.5 < d <= max_m:
                    b = math.degrees(math.atan2(de, dn))
                    k = int(((b - heading + 180) % 360) // 2)
                    if d > far.get(k, (0, -1))[1]:
                        far[k] = (b, d)
        if not far:
            self._viewsheds[key] = {}
            return {}
        pts = [far[k] for k in sorted(far)]          # left to right across the view
        if len(pts) >= 9:                            # median over 9 slices, then a 3-slice mean: no spikes, no zigzag
            d = np.array([p[1] for p in pts]); dp = np.pad(d, 4, mode="edge")
            d = np.array([np.median(dp[k:k + 9]) for k in range(len(d))])
            d = np.convolve(np.pad(d, 1, mode="edge"), np.ones(3) / 3, "valid")
            pts = [(b, float(dd)) for (b, _), dd in zip(pts, d)]
        out = {}
        for r in ranges:
            poly = [(cam["lat"], cam["lon"])]
            for b, d in pts:
                dd = min(d, r)
                la, lo = crs_to_wgs84(cam["E"] + dd * math.sin(math.radians(b)), cam["N"] + dd * math.cos(math.radians(b)), SWEREF)
                poly.append((float(la), float(lo)))
            out[r] = poly
        self._viewsheds[key] = out
        return out

    # ------------------------------------------------------------- the guessing game
    def _box_for(self, event_id, track_id, f):
        for r in self.boxes_at.get((event_id, f), []):
            if self.track_of_box.get((event_id, f, round(_num(r["foot_u"]), 1), round(_num(r["foot_v"]), 1))) == track_id:
                return [_num(r[k]) for k in ("x1", "y1", "x2", "y2")]
        return None

    def game_pool(self, n=12, width=1152, quality=74, min_m=3.0, max_m=60.0, seed=7):
        """Rounds for the 'guess where the deer stands' game, JSON-ready: one box per deer track (day clips, the
        middle box with a ground position between min_m and max_m), spread over the cameras. Each round: the frame
        (base64 JPEG), a zoomed crop of the deer, its box, the camera, and the model's position (+ 90 % region)."""
        import base64, random

        def jpg(img, q=quality):
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

        by_cam = defaultdict(list)
        for eid, trs in self.tracks.items():
            e = self.events.get(eid)
            if not e or any(rs and rs[0].get("night") == "True" for (k, _), rs in self.boxes_at.items() if k == eid):
                continue
            for tid, rs in trs.items():
                ok = [r for r in rs if math.isfinite(r["lat"]) and min_m <= r["dist_m"] <= max_m
                      and self._box_for(eid, tid, r["frame_index"])]
                if ok:
                    by_cam[e["device_serial"]].append((eid, tid, ok[len(ok) // 2]))
        rng = random.Random(seed)
        for v in by_cam.values():
            rng.shuffle(v)
        picks, cams = [], sorted(by_cam)
        while len(picks) < n and any(by_cam[c] for c in cams):      # round robin: every camera gets a turn
            for c in cams:
                if by_cam[c] and len(picks) < n:
                    picks.append(by_cam[c].pop())
        out = []
        for eid, tid, r in picks:
            f, cam = r["frame_index"], self.events[eid]["device_serial"]
            img = self.frame(eid, f)
            if img is None:
                continue
            x1, y1, x2, y2 = self._box_for(eid, tid, f)
            s = max(x2 - x1, y2 - y1) * 2.8 + 60
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            a, b = int(max(0, min(W - s, cx - s / 2))), int(max(0, min(H - s, cy - s / 2)))
            crop = cv2.resize(img[b:b + int(s), a:a + int(s)], (300, 300), interpolation=cv2.INTER_CUBIC)
            h = int(round(width * H / W))
            reg = self.ellipses.get((eid, tid, f))
            c, rec = self.cam_pos[cam], self.cameras[cam]
            out.append(dict(
                event_id=eid, camera=cam, site=rec.get("site", "").replace("sattra_gard_", "").replace("_", " "),
                heading=rec.get("camera_heading_deg", 0), time_local=self.events[eid].get("event_time_local", ""),
                cam=[c["lat"], c["lon"]], frame=jpg(cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)),
                crop=jpg(crop, 82), box=[round(v, 1) for v in (x1, y1, x2, y2)],
                answer=[round(r["lat"], 7), round(r["lon"], 7)], dist=round(r["dist_m"], 1),
                label=short(tid), color=self.track_color[tid],
                region=None if not reg else [[round(la, 7), round(lo, 7)] for lo, la in reg["geometry"]["coordinates"][0]]))
        return dict(rounds=out, W=W, H=H, geometry="none" if self.geo is None else "stand-in" if self.stand_in else "real")

    # ------------------------------------------------------------- deer life (dating, Strava, tabloid)
    NAMES = ["Astrid", "Björn", "Freja", "Sven", "Greta", "Olof", "Maja", "Nils", "Ingrid", "Lasse", "Elsa", "Sixten",
             "Tove", "Bosse", "Saga", "Ebbe", "Linnea", "Gustav", "Signe", "Harald", "Wilma", "Folke", "Ylva", "Torsten",
             "Klara", "Arvid", "Hedda", "Ludde", "Majken", "Viggo", "Siri", "Egon", "Alva", "Rune", "Selma", "Knut", "Dagny"]

    def deer_profiles(self, width=760, quality=76, min_rows=3):
        """One profile per deer track, JSON-ready, for the 'Deer life' page: a portrait crop, a wider shot, the
        route (lat/lon and metres east/north of the camera), and stats from the track rows: distance walked, time,
        pace, top speed, closest approach to the camera and to the nearest road, time spent standing still."""
        import base64

        def jpg(img, q=quality):
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

        def fin(*v):
            return all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)

        out = []
        for eid in sorted(self.tracks, key=lambda e: self.events.get(e, {}).get("event_time_local", "")):
            e = self.events.get(eid)
            if not e:
                continue
            cam = e["device_serial"]; rec = self.cameras.get(cam, {})
            night = next((rs[0].get("night") == "True" for (k, _), rs in self.boxes_at.items() if k == eid and rs), False)
            for tid, rs in sorted(self.tracks[eid].items(), key=lambda kv: kv[1][0]["frame_index"]):
                ok = [r for r in rs if fin(r["lat"], r["east_m"])]
                if len(ok) < min_rows:
                    continue
                # route, smoothed over 3 boxes so box jitter does not count as walking
                E = np.array([r["east_m"] for r in ok]); N = np.array([r["north_m"] for r in ok])
                k = np.ones(3) / 3
                Es = np.convolve(np.pad(E, 1, mode="edge"), k, "valid"); Ns = np.convolve(np.pad(N, 1, mode="edge"), k, "valid")
                walked = float(np.sum(np.hypot(np.diff(Es), np.diff(Ns))))
                secs = (ok[-1]["frame_index"] - ok[0]["frame_index"]) / FPS
                sp = [r["speed_mps"] for r in ok if fin(r["speed_mps"])]
                hd = [r["heading_deg"] for r in ok if fin(r["heading_deg"], r["speed_mps"]) and r["speed_mps"] > 0.15]
                road = [(self.road_status(cam, r), r) for r in ok]
                road = [(s, r) for s, r in road if s]
                near = min(road, key=lambda sr: sr[0]["dist_m"]) if road else None
                still = sum(1 for r in ok if str(r.get("static")) == "True" or (fin(r["speed_mps"]) and r["speed_mps"] < 0.15))
                # portrait: the most confident box
                best = max((r for r in ok if self._box_for(eid, tid, r["frame_index"])), key=lambda r: r["score"], default=None)
                crop = shot = None
                if best is not None:
                    img = self.frame(eid, best["frame_index"])
                    if img is not None:
                        x1, y1, x2, y2 = self._box_for(eid, tid, best["frame_index"])
                        s = max(x2 - x1, y2 - y1) * 2.2 + 50
                        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                        a, b = int(max(0, min(W - s, cx - s / 2))), int(max(0, min(H - s, cy - s / 2)))
                        crop = jpg(cv2.resize(img[b:b + int(s), a:a + int(s)], (420, 420), interpolation=cv2.INTER_CUBIC))
                        sw = min(W, max(s * 3.2, 900)); sh = sw * 9 / 16
                        a2, b2 = int(max(0, min(W - sw, cx - sw / 2))), int(max(0, min(H - sh, cy - sh / 2)))
                        shot = jpg(cv2.resize(img[b2:b2 + int(sh), a2:a2 + int(sw)], (width, int(width * 9 / 16)),
                                              interpolation=cv2.INTER_AREA))
                c = self.cam_pos[cam]
                out.append(dict(
                    id=tid, label=short(tid), event_id=eid, camera=cam, color=self.track_color[tid],
                    site=rec.get("site", "").replace("sattra_gard_", "").replace("_", " "),
                    heading=rec.get("camera_heading_deg"), time_local=e.get("event_time_local", ""), night=bool(night),
                    cam=[c["lat"], c["lon"]], crop=crop, shot=shot,
                    route=[[round(r["lat"], 7), round(r["lon"], 7)] for r in ok],
                    en=[[round(float(x), 2), round(float(y), 2)] for x, y in zip(Es, Ns)],
                    last=[round(ok[-1]["lat"], 7), round(ok[-1]["lon"], 7)],
                    stats=dict(
                        walked_m=round(walked, 1), secs=round(secs, 1), boxes=len(ok),
                        avg_mps=round(walked / secs, 2) if secs > 0 else 0.0,
                        top_mps=round(max(sp), 2) if sp else 0.0,
                        near_cam_m=round(min(r["dist_m"] for r in ok), 1), far_cam_m=round(max(r["dist_m"] for r in ok), 1),
                        still_pct=round(100 * still / len(ok)),
                        heading=round(float(np.degrees(np.arctan2(np.mean(np.sin(np.radians(hd))), np.mean(np.cos(np.radians(hd))))) % 360))
                        if hd else None,
                        road_m=round(near[0]["dist_m"], 1) if near else None, road=near[0]["road"] if near else None,
                        road_ll=[round(v, 7) for v in near[0]["road_latlon"]] if near else None,
                        closing=round(max((s["closing_mps"] for s, _ in road if fin(s["closing_mps"])), default=0.0), 2),
                        alerts=sum(1 for s, _ in road if s["alert"]),
                        score=round(float(np.mean([r["score"] for r in ok if fin(r["score"])] or [0])), 2))))
        for i, p in enumerate(out):
            p["name"] = self.NAMES[i % len(self.NAMES)] + ("" if i < len(self.NAMES) else f" {i // len(self.NAMES) + 1}")
        return dict(deer=out, geometry="none" if self.geo is None else "stand-in" if self.stand_in else "real")

    # ------------------------------------------------------------- one clip for the browser
    def bundle(self, event_id, width=1280, quality=74, roads_within_m=700):
        """Everything the browser player needs for one clip, JSON-ready: JPEG frames (base64), boxes per track,
        track rows with positions, road status and 90 % regions, viewshed, roads near the camera, metadata."""
        import base64
        e = self.events[event_id]; cam = e["device_serial"]; rec = self.cameras.get(cam, {})
        n = self.n_frames(event_id)
        frames, cap = [], cv2.VideoCapture(os.path.join(self.data_dir, e["video"]))
        h = int(round(width * H / W))
        for _ in range(n):
            ok, img = cap.read()
            if not ok:
                break
            ok, buf = cv2.imencode(".jpg", cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA),
                                   [cv2.IMWRITE_JPEG_QUALITY, quality])
            frames.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())
        cap.release()

        def num(v, nd=2):
            v = _num(v)
            return round(v, nd) if math.isfinite(v) else None

        boxes = defaultdict(dict)                    # track -> frame -> [x1, y1, x2, y2]
        loose = defaultdict(list)                    # frame -> boxes without a track
        for (eid, f), rs in self.boxes_at.items():
            if eid != event_id:
                continue
            for r in rs:
                fu, fv = _num(r["foot_u"]), _num(r["foot_v"])
                tid = self.track_of_box.get((eid, f, round(fu, 1), round(fv, 1)))
                xy = [num(r[k], 1) for k in ("x1", "y1", "x2", "y2")]
                (boxes[tid].__setitem__(f, xy) if tid else loose[f].append(xy))
        dropped = defaultdict(list)
        for (eid, f), rs in self.dropped_at.items():
            if eid == event_id:
                for r in rs:
                    dropped[f].append(dict(b=[num(r[k], 1) for k in ("x1", "y1", "x2", "y2")], why=r.get("reason", "")))
        tracks = []
        trs = self.tracks.get(event_id, {})
        for tid in sorted(trs, key=lambda t: trs[t][0]["frame_index"]):
            rows = []
            for r in trs[tid]:
                f = r["frame_index"]
                rs_ = self.road_status(cam, r)
                reg = self.ellipses.get((event_id, tid, f))
                rows.append(dict(
                    f=f, lat=num(r["lat"], 7), lon=num(r["lon"], 7), d=num(r["dist_m"]), sp=num(r["speed_mps"]),
                    hd=num(r["heading_deg"], 1), fu=num(r["foot_u"], 1), fv=num(r["foot_v"], 1), sc=num(r["score"]),
                    st=str(r.get("static")) == "True",
                    box=boxes.get(tid, {}).get(f),
                    road=None if not rs_ else dict(d=num(rs_["dist_m"], 1), c=num(rs_["closing_mps"]), name=rs_["road"],
                                                   ll=[round(v, 7) for v in rs_["road_latlon"]], alert=bool(rs_["alert"])),
                    reg=None if not reg else dict(
                        ring=[[round(la, 7), round(lo, 7)] for lo, la in reg["geometry"]["coordinates"][0]],
                        lo=reg["properties"].get("dist_lo_m"), hi=reg["properties"].get("dist_hi_m"))))
            tracks.append(dict(id=tid, label=short(tid), color=self.track_color[tid], rows=rows))
        c = self.cam_pos[cam]
        vs = self.viewshed(cam)
        hd = math.radians(rec.get("camera_heading_deg", 0) - 38)      # labels off-axis, away from the deer
        labels = []
        for r in vs:
            la, lo = crs_to_wgs84(c["E"] + r * math.sin(hd), c["N"] + r * math.cos(hd), SWEREF)
            labels.append(dict(r=r, ll=[float(la), float(lo)]))
        roads = []
        if self.roads:
            for ln in self.roads["lines"]:
                if np.min(np.hypot(ln["EN"][:, 0] - c["E"], ln["EN"][:, 1] - c["N"])) <= roads_within_m:
                    roads.append(dict(name=ln["name"], ll=[[round(a, 7), round(b, 7)] for a, b in ln["latlon"]]))
        night = next((rs[0].get("night") == "True" for (eid, _), rs in self.boxes_at.items() if eid == event_id and rs), None)
        return dict(
            event_id=event_id, camera=cam, site=rec.get("site", "").replace("sattra_gard_", "").replace("_", " "),
            heading=rec.get("camera_heading_deg"), time_local=e.get("event_time_local", ""), night=night,
            n=len(frames) or n, fps=FPS, gap=MAX_GAP_FRAMES, W=W, H=H, frames=frames,
            loose={str(k): v for k, v in loose.items()}, dropped={str(k): v for k, v in dropped.items()},
            tracks=tracks, cam=dict(lat=c["lat"], lon=c["lon"], fitted=c["fitted"],
                                    rec=[rec.get("camera_lat"), rec.get("camera_lon")]),
            viewshed={str(r): [[round(a, 7), round(b, 7)] for a, b in p] for r, p in vs.items()}, range_labels=labels,
            roads=roads, alert_m=ALERT_M, approach=APPROACH_MPS, deter_m=DETER_M, deter_mps=DETER_MPS,
            geometry="none" if self.geo is None else "stand-in" if self.stand_in else "real",
            boxes_source=self.boxes_source.split(":")[0], has_regions=bool(self.ellipses))

    # ------------------------------------------------------------------- roads
    def _load_roads(self, path):
        gj = _json(path)
        if not gj:
            return None
        lines = []
        for f in gj.get("features", []):
            g = f.get("geometry") or {}
            parts = [g["coordinates"]] if g.get("type") == "LineString" else g.get("coordinates", []) if g.get("type") == "MultiLineString" else []
            for coords in parts:
                if len(coords) < 2:
                    continue
                lon, lat = np.array(coords, float).T
                E, N = wgs84_to_crs(lat, lon, SWEREF)
                lines.append(dict(name=(f.get("properties") or {}).get("name") or (f.get("properties") or {}).get("highway") or "road",
                                  latlon=list(zip(lat.tolist(), lon.tolist())), EN=np.c_[E, N]))
        if not lines:
            return None
        A = np.vstack([l["EN"][:-1] for l in lines]); B = np.vstack([l["EN"][1:] for l in lines])
        names = [l["name"] for l in lines for _ in range(len(l["EN"]) - 1)]
        return dict(lines=lines, A=A, B=B, names=names)

    def nearest_road(self, E, N):
        """-> (distance m, (E, N) of the nearest road point, road name), or None without a road file."""
        if self.roads is None:
            return None
        A, B = self.roads["A"], self.roads["B"]
        P = np.array([E, N]); AB = B - A
        t = np.clip(((P - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-9), 0, 1)
        Q = A + t[:, None] * AB
        d = np.hypot(*(Q - P).T)
        j = int(np.argmin(d))
        return float(d[j]), (float(Q[j, 0]), float(Q[j, 1])), self.roads["names"][j]

    def road_status(self, camera, row):
        """For one deer: distance to the nearest road, closing speed (m/s, > 0 = towards it), alert flag."""
        cam = self.cam_pos.get(camera)
        if cam is None or not math.isfinite(row["east_m"]):
            return None
        E, N = cam["E"] + row["east_m"], cam["N"] + row["north_m"]
        nr = self.nearest_road(E, N)
        if nr is None:
            return None
        d, (qe, qn), name = nr
        closing = float("nan")
        if math.isfinite(row["speed_mps"]) and math.isfinite(row["heading_deg"]) and d > 1e-6:
            h = math.radians(row["heading_deg"])
            closing = row["speed_mps"] * (math.sin(h) * (qe - E) + math.cos(h) * (qn - N)) / d
        la, lo = crs_to_wgs84(qe, qn, SWEREF)
        return dict(dist_m=d, closing_mps=closing, road=name, road_latlon=(float(la), float(lo)),
                    alert=d <= ALERT_M and math.isfinite(closing) and closing >= APPROACH_MPS)


def short(track_id):
    return track_id.split("_")[-1] if track_id else ""
