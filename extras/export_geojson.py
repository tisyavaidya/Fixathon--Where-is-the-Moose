"""One-command GeoJSON export: everything we know about a Flox event, as a WGS84 FeatureCollection.

    python extras/export_geojson.py --event <event_id>     # one event
    python extras/export_geojson.py --all                  # every event in events.csv
    python extras/export_geojson.py --all --map            # also a folium map (HTML) of the busiest event

Per event (extras/out/geojson/<event_id>.geojson), features tagged with properties.kind:
  camera      Point       fitted position, heading, height, tilt (geo.camera_pose)
  viewshed    Polygon     ground the camera watches, clipped at 10 / 25 / 50 m (the app's FloxApp.viewshed)
  track       LineString  one per track: track_id, start/end time UTC, mean speed, heading, n_boxes
  box         Point       one per tracked box with a ground position: frame_index, time_s, score, distance_m,
                          semi_major_m / semi_minor_m of its 90 % region (results/uncertainty/uncertainty.csv)
  region90    Polygon     the 90 % region of that box (results/uncertainty/ellipses.geojson): an annular sector
                          (percentiles of distance x bearing), not a true ellipse - see scripts/uncertainty.py
Nothing is recomputed: positions come from results/tracks.csv (geo.pixel_to_latlon), regions from the pipeline's
uncertainty stage. Coordinates are [lon, lat] (EPSG:4326, RFC 7946); every file is checked for NaN and reloaded.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

VIEW_RANGES = (10, 25, 50)


def _f(x):
    """float or None (GeoJSON has no NaN)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _ccw(ring):
    """Exterior ring counter-clockwise and closed (RFC 7946 right-hand rule). ring: [[lon, lat], ...]."""
    if ring[0] != ring[-1]:
        ring = ring + [ring[0]]
    area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring[:-1], ring[1:]))
    return ring if area > 0 else ring[::-1]


def _feature(kind, geometry, **props):
    return dict(type="Feature", properties=dict(kind=kind, **props), geometry=geometry)


def load_tables(results, data):
    """events.csv, tracks.csv and the uncertainty rows, keyed the way export_event wants them."""
    events = {r["event_id"]: r for r in csv.DictReader(open(os.path.join(data, "events.csv")))}
    tracks = list(csv.DictReader(open(os.path.join(results, "tracks.csv"))))
    unc_path = os.path.join(results, "uncertainty", "uncertainty.csv")
    unc = {(r["event_id"], r["track_id"], int(r["frame_index"])): r
           for r in (csv.DictReader(open(unc_path)) if os.path.exists(unc_path) else [])}
    return events, tracks, unc


def load_inputs(results, data):
    from geocam.floxapp import FloxApp
    app = FloxApp(ROOT, data, results, os.path.join(ROOT, "calib"), os.path.join(ROOT, "data", "roads.geojson"),
                  [os.path.join(ROOT, "geo.py")])
    return (app, *load_tables(results, data))


def export_for_app(app, event_ids, results, data):
    """For the Streamlit app: reuse its loaded FloxApp. Returns {event_id: GeoJSON text} (NaN-free, checked)."""
    events, tracks, unc = load_tables(results, data)
    out = {}
    for eid in event_ids:
        if eid in events:
            out[eid] = json.dumps(export_event(eid, app, events, tracks, unc), allow_nan=False)
    return out


def export_event(eid, app, events, tracks, unc):
    import geo
    ev = events[eid]
    cam = ev["device_serial"]
    t0 = datetime.fromisoformat(ev["event_time_utc"])
    iso = lambda s: (t0 + timedelta(seconds=float(s))).isoformat().replace("+00:00", "Z")
    pose = geo.camera_pose(cam)
    feats = [_feature("camera", dict(type="Point", coordinates=[pose["lon"], pose["lat"]]),
                      camera=cam, site=ev["site"], heading_deg=_f(pose["heading_deg"]), height_m=_f(pose["height_m"]),
                      tilt_deg=_f(pose["tilt_deg"]), fitted=bool(pose["fitted"]), method=pose["method"],
                      event_id=eid, event_time_utc=iso(0))]
    for r, poly in sorted(app.viewshed(cam, ranges=VIEW_RANGES).items()):
        ring = _ccw([[float(lo), float(la)] for la, lo in poly])
        feats.append(_feature("viewshed", dict(type="Polygon", coordinates=[ring]), camera=cam, range_m=r))

    rows = [r for r in tracks if r["event_id"] == eid]
    by_track = {}
    for r in rows:
        by_track.setdefault(r["track_id"], []).append(r)
    skipped = 0
    for tid, rs in sorted(by_track.items()):
        rs.sort(key=lambda r: int(r["frame_index"]))
        placed = [r for r in rs if _f(r["lat"]) is not None and _f(r["lon"]) is not None]
        skipped += len(rs) - len(placed)
        if placed:
            # mean speed = path length on the ground / time between first and last placed box
            path = sum(math.hypot(float(b["east_m"]) - float(a["east_m"]), float(b["north_m"]) - float(a["north_m"]))
                       for a, b in zip(placed[:-1], placed[1:]))
            dt = float(placed[-1]["t_s"]) - float(placed[0]["t_s"])
            de = float(placed[-1]["east_m"]) - float(placed[0]["east_m"])
            dn = float(placed[-1]["north_m"]) - float(placed[0]["north_m"])
            props = dict(track_id=tid, camera=cam, event_id=eid, n_boxes=len(rs), n_placed=len(placed),
                         start_time_utc=iso(rs[0]["t_s"]), end_time_utc=iso(rs[-1]["t_s"]),
                         mean_speed_mps=round(path / dt, 3) if dt > 0 else None,
                         heading_deg=round(math.degrees(math.atan2(de, dn)) % 360, 1) if math.hypot(de, dn) > 0.5 else None,
                         path_m=round(path, 2))
            coords = [[float(r["lon"]), float(r["lat"])] for r in placed]
            geom = dict(type="LineString", coordinates=coords) if len(coords) > 1 else dict(type="Point", coordinates=coords[0])
            feats.append(_feature("track", geom, **props))
        for r in placed:
            fi = int(r["frame_index"])
            u = unc.get((eid, tid, fi), {})
            feats.append(_feature("box", dict(type="Point", coordinates=[float(r["lon"]), float(r["lat"])]),
                                  track_id=tid, event_id=eid, frame_index=fi, time_s=_f(r["t_s"]), time_utc=iso(r["t_s"]),
                                  score=_f(r["score"]), distance_m=_f(r["dist_m"]), foot_u=_f(r["foot_u"]), foot_v=_f(r["foot_v"]),
                                  semi_major_m=_f(u.get("semi_major_m")), semi_minor_m=_f(u.get("semi_minor_m")),
                                  region=u.get("region")))
            reg = app.ellipses.get((eid, tid, fi))
            if reg:
                ring = _ccw([[float(x), float(y)] for x, y in reg["geometry"]["coordinates"][0]])
                feats.append(_feature("region90", dict(type="Polygon", coordinates=[ring]), track_id=tid, event_id=eid,
                                      frame_index=fi, dist_lo_m=_f(reg["properties"].get("dist_lo_m")),
                                      dist_hi_m=_f(reg["properties"].get("dist_hi_m")), level=0.9))
    fc = dict(type="FeatureCollection", name=eid,
              properties=dict(event_id=eid, camera=cam, site=ev["site"], event_time_utc=iso(0), crs="EPSG:4326",
                              boxes_without_position=skipped, source="Fixathon: geo.py + results/tracks.csv + results/uncertainty"),
              features=feats)
    return fc


def validate(path):
    """Reload with json (NaN/Infinity rejected) and check every coordinate is a finite lon/lat."""
    def no_const(c):
        raise ValueError(f"non-finite number {c}")
    fc = json.load(open(path), parse_constant=no_const)
    assert fc["type"] == "FeatureCollection"

    def walk(c):
        if isinstance(c[0], (int, float)):
            lon, lat = c[:2]
            assert math.isfinite(lon) and math.isfinite(lat) and -180 <= lon <= 180 and -90 <= lat <= 90, c
        else:
            for x in c:
                walk(x)
    kinds = {}
    for f in fc["features"]:
        walk(f["geometry"]["coordinates"])
        kinds[f["properties"]["kind"]] = kinds.get(f["properties"]["kind"], 0) + 1
    return kinds


def folium_map(fc, path):
    import folium
    cam = next(f for f in fc["features"] if f["properties"]["kind"] == "camera")
    lon, lat = cam["geometry"]["coordinates"]
    m = folium.Map(location=[lat, lon], zoom_start=18, max_zoom=21, tiles=None)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri World Imagery", name="Aerial", max_zoom=21, max_native_zoom=19).add_to(m)
    pick = lambda k: dict(type="FeatureCollection", features=[f for f in fc["features"] if f["properties"]["kind"] == k])
    folium.GeoJson(pick("viewshed"), name="Viewshed 10/25/50 m",
                   style_function=lambda f: dict(color="#e39a45", weight=1, fillOpacity=0.08, dashArray="4 4")).add_to(m)
    folium.GeoJson(pick("region90"), name="90 % regions",
                   style_function=lambda f: dict(color="#8a6fd0", weight=0.6, fillOpacity=0.10)).add_to(m)
    folium.GeoJson(pick("track"), name="Tracks", style_function=lambda f: dict(color="#ffffff", weight=3),
                   tooltip=folium.GeoJsonTooltip(["track_id", "n_boxes", "mean_speed_mps", "heading_deg"])).add_to(m)
    folium.GeoJson(pick("box"), name="Boxes", marker=folium.CircleMarker(radius=3, color="#d9607a", fill=True, fill_opacity=1),
                   tooltip=folium.GeoJsonTooltip(["track_id", "frame_index", "distance_m", "semi_major_m", "semi_minor_m"])).add_to(m)
    folium.Marker([lat, lon], tooltip=f"{cam['properties']['camera']} · heading {cam['properties']['heading_deg']}°",
                  icon=folium.Icon(color="orange", icon="camera", prefix="fa")).add_to(m)
    folium.LayerControl().add_to(m)
    m.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--event", help="event_id from events.csv")
    g.add_argument("--all", action="store_true", help="every event")
    ap.add_argument("--map", action="store_true", help="also write a folium HTML map (the event given, or the busiest)")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "flox_challenge_a_pixel_to_gps"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "extras", "out", "geojson"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    app, events, tracks, unc = load_inputs(a.results, a.data)
    if a.event and a.event not in events:
        sys.exit(f"unknown event {a.event}; see {a.data}/events.csv")
    todo = sorted(events) if a.all else [a.event]
    best = None
    for eid in todo:
        fc = export_event(eid, app, events, tracks, unc)
        path = os.path.join(a.out, f"{eid}.geojson")
        with open(path, "w") as fh:
            json.dump(fc, fh, allow_nan=False)
        kinds = validate(path)
        n_tracks = kinds.get("track", 0)
        print(f"{eid}  {fc['properties']['camera']}  " + "  ".join(f"{k}={v}" for k, v in sorted(kinds.items())) +
              (f"  (boxes without a ground position: {fc['properties']['boxes_without_position']})"
               if fc["properties"]["boxes_without_position"] else ""))
        if best is None or n_tracks > best[0]:
            best = (n_tracks, eid, fc)
    print(f"\n{len(todo)} file(s) in {a.out}, all reloaded with json: no NaN, coordinates finite lon/lat")
    if a.map and best:
        mp = os.path.join(a.out, f"{best[1]}_map.html")
        folium_map(best[2], mp)
        print(f"map: {mp}")


if __name__ == "__main__":
    main()
