"""Accumulated deer paths per camera: every day clip of one camera on one folium map.

    python extras/path_map.py                       # every camera -> extras/out/paths_<device_serial>.html
    python extras/path_map.py --camera EDGE-001-000068
    python extras/path_map.py --include-night       # night (infrared) clips too
    uv run --with playwright python extras/path_map.py --png   # also a PNG screenshot per map (needs Chrome)

Per camera, layers (switchable top right):
  Tracks       one line per track, coloured by clip (the app's track palette, in clip-time order); tooltip: clip time,
               track, number of mapped boxes, path length
  Density      folium HeatMap of every mapped foot point (results/tracks.csv lat/lon, still deer included)
  Viewshed     the ground the camera sees, out to 50 m (FloxApp.viewshed), as an outline
  Camera       fitted position and heading (geo.camera_pose)
A legend lists the clips with their colour. Nothing is recomputed: positions are the pipeline's (geo.pixel_to_latlon
via results/tracks.csv); clip day/night is the tracks.csv `night` flag.
"""
from __future__ import annotations

import argparse
import html
import math
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "extras")]

from export_geojson import load_inputs  # noqa: E402  (same FloxApp + tables as the GeoJSON export)

ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def collect(tracks, events, camera, include_night=False):
    """Clips of one camera, oldest first: [(event_id, local time, night, {track_id: [(lat, lon, east, north), ...]})]."""
    by_event = defaultdict(lambda: defaultdict(list))
    night = {}
    for r in tracks:
        if r["camera"] != camera:
            continue
        night[r["event_id"]] = r.get("night") == "True"
        lat, lon = _num(r["lat"]), _num(r["lon"])
        if lat is None or lon is None:
            continue
        by_event[r["event_id"]][r["track_id"]].append((int(r["frame_index"]), lat, lon, _num(r["east_m"]), _num(r["north_m"])))
    clips = []
    for eid, trs in by_event.items():
        if night.get(eid) and not include_night:
            continue
        trs = {tid: [p[1:] for p in sorted(pts)] for tid, pts in trs.items()}
        clips.append((eid, events.get(eid, {}).get("event_time_local", "")[:16].replace("T", " "), night.get(eid, False), trs))
    return sorted(clips, key=lambda c: c[1])


def _path_m(pts):
    return sum(math.hypot(b[2] - a[2], b[3] - a[3]) for a, b in zip(pts[:-1], pts[1:])
               if None not in (a[2], a[3], b[2], b[3]))


def build_map(app, camera, clips, site=""):
    import folium
    from folium.plugins import HeatMap
    import geo
    from geocam.floxapp import PALETTE

    pose = geo.camera_pose(camera)
    m = folium.Map(location=[pose["lat"], pose["lon"]], zoom_start=19, max_zoom=21, tiles=None, control_scale=True)
    folium.TileLayer(ESRI, attr="Esri World Imagery", name="Aerial", max_zoom=21, max_native_zoom=18).add_to(m)   # same as the app: Esri has no tiles past 18 here

    pts = [(la, lo) for _, _, _, trs in clips for ps in trs.values() for la, lo, *_ in ps]
    if pts:
        HeatMap(pts, name="Density (mapped foot points)", radius=16, blur=18, min_opacity=0.25, max_zoom=21).add_to(m)

    view = app.viewshed(camera, ranges=(50,)).get(50)
    if view:
        vg = folium.FeatureGroup(name="Viewshed 50 m")
        folium.Polygon([[la, lo] for la, lo in view], color="#ffffff", weight=1.5, dash_array="5 5", fill=False,
                       tooltip="what the camera sees, out to 50 m").add_to(vg)
        vg.add_to(m)

    lines = folium.FeatureGroup(name="Tracks (colour = clip)")
    legend = []
    for i, (eid, when, night, trs) in enumerate(clips):
        color = PALETTE[i] if i < len(PALETTE) else "#ffffff"      # > 8 clips: the rest in white, said in the legend
        n = 0
        for tid, ps in sorted(trs.items()):
            if len(ps) < 2:
                continue
            n += 1
            tip = (f"{html.escape(when)}{' (night)' if night else ''} · track {html.escape(tid.split('_')[-1])}<br>"
                   f"{len(ps)} mapped boxes · path {_path_m(ps):.1f} m")
            latlon = [(la, lo) for la, lo, *_ in ps]
            folium.PolyLine(latlon, color="#1b2a1d", weight=6, opacity=0.5).add_to(lines)   # dark casing for the imagery
            folium.PolyLine(latlon, color=color, weight=3.5, opacity=0.95, tooltip=tip).add_to(lines)
            folium.CircleMarker(latlon[-1], radius=3.5, color=color, fill=True, fill_opacity=1, weight=1).add_to(lines)
        legend.append((color, when + (" · night" if night else ""), n))
    lines.add_to(m)

    folium.Marker([pose["lat"], pose["lon"]], tooltip=f"{camera} · heading {pose['heading_deg']:.0f}°",
                  icon=folium.Icon(color="orange", icon="camera", prefix="fa")).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    if pts:
        lats, lons = [p[0] for p in pts] + [pose["lat"]], [p[1] for p in pts] + [pose["lon"]]
        m.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(60, 60), max_zoom=20)

    rows = "".join(f'<div><span style="background:{c}"></span>{html.escape(w)} <i>{n} track{"s" if n != 1 else ""}</i></div>'
                   for c, w, n in legend)
    m.get_root().html.add_child(folium.Element(f"""
<div style="position:fixed;left:12px;bottom:24px;z-index:9999;background:rgba(251,250,244,.95);border-radius:12px;
  padding:10px 12px;font:12px/1.5 system-ui,sans-serif;color:#3d5a40;box-shadow:0 6px 18px rgba(0,0,0,.25);max-width:280px">
  <b style="font-size:13px">{html.escape(site or camera)} · {html.escape(camera[-6:])}</b><br>
  {len(clips)} clip(s), {len(pts)} mapped foot points
  <style>.lg span{{display:inline-block;width:14px;height:4px;border-radius:2px;margin-right:6px;vertical-align:3px}}
  .lg i{{color:#6f8571}}</style>
  <div class="lg" style="margin-top:4px">{rows or '<i>no mapped tracks</i>'}</div>
  {'<div style="color:#6f8571">more than 8 clips: the extra ones are white</div>' if len(clips) > len(PALETTE) else ''}
</div>"""))
    return m, len(pts)


def map_html(app, tracks, events, camera, include_night=False):
    """For the Streamlit app: the map of one camera as an HTML string (reuses the app's loaded FloxApp)."""
    clips = collect(tracks, events, camera, include_night)
    site = next((e["site"] for e in events.values() if e["device_serial"] == camera), "")
    m, _ = build_map(app, camera, clips, site.replace("_", " "))
    return m.get_root().render()


def screenshot(html_path, png_path):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        pg = b.new_page(viewport={"width": 1200, "height": 850})
        pg.goto("file://" + os.path.abspath(html_path))
        pg.wait_for_timeout(4000)                     # tiles
        pg.screenshot(path=png_path)
        b.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--camera", help="device_serial (default: every camera in tracks.csv)")
    ap.add_argument("--include-night", action="store_true", help="also night (infrared) clips")
    ap.add_argument("--png", action="store_true", help="also a PNG screenshot per map (needs playwright + Chrome)")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "flox_challenge_a_pixel_to_gps"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "extras", "out"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    app, events, tracks, _ = load_inputs(a.results, a.data)
    cams = sorted({r["camera"] for r in tracks})
    if a.camera and a.camera not in cams:
        sys.exit(f"no tracks for {a.camera}; cameras with tracks: {', '.join(cams)}")
    for cam in [a.camera] if a.camera else cams:
        clips = collect(tracks, events, cam, a.include_night)
        site = next((e["site"] for e in events.values() if e["device_serial"] == cam), "")
        m, n_pts = build_map(app, cam, clips, site.replace("_", " "))
        path = os.path.join(a.out, f"paths_{cam}.html")
        m.save(path)
        n_tr = sum(sum(1 for ps in trs.values() if len(ps) > 1) for *_, trs in clips)
        print(f"{cam}: {len(clips)} {'' if a.include_night else 'day '}clip(s), {n_tr} tracks, {n_pts} foot points -> {path}")
        if a.png:
            try:
                screenshot(path, path[:-5] + ".png")
                print(f"  png: {path[:-5]}.png")
            except Exception as e:                     # optional: no playwright / no Chrome
                print(f"  png skipped ({type(e).__name__}: {e}); run with: uv run --with playwright python extras/path_map.py --png")


if __name__ == "__main__":
    main()
