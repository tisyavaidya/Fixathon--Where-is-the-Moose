"""Where exactly is that deer? Streamlit app for Flox's edge cameras at Sättra Gård (team plan, track C).

    pip install -r requirements.txt
    python app/app.py                 # relaunches itself with `streamlit run`
    streamlit run app/app.py -- --data data/flox_challenge_a_pixel_to_gps --results results

Streamlit picks the camera and clip; the player (app/player.html) runs in the browser so playback is smooth:
the clip frame with boxes and foot points, an aerial map with the viewshed, deer gliding along their tracks with
90 % regions, roads and a road alert, a timeline of every track, and distance, speed and heading per deer.
Inputs and who makes them: see geocam/floxapp.py.
"""
import argparse, json, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import streamlit as st
from streamlit import runtime

THEME = ["--theme.base=light", "--theme.primaryColor=#5e8b5f", "--theme.backgroundColor=#f4f1e6",   # also in .streamlit/config.toml
         "--theme.secondaryBackgroundColor=#e9efe2", "--theme.textColor=#3d5a40"]
if __name__ == "__main__" and not runtime.exists():
    # Started as `python app/app.py` (e.g. the editor's Run button): there is no Streamlit server then,
    # so widgets return None and st.stop() does nothing. Relaunch properly: streamlit run app.py -- <args>
    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", os.path.abspath(__file__), *THEME, "--", *sys.argv[1:]]
    sys.exit(stcli.main())

st.set_page_config(page_title="Where exactly is that deer?", page_icon="🦌", layout="wide",
                   initial_sidebar_state="collapsed")
try:
    import streamlit.components.v1 as components
    from geocam.floxapp import FloxApp
except ModuleNotFoundError as e:
    st.error(f"Missing Python package '{e.name}'. Install the requirements with the same Python "
             f"that runs Streamlit:\n\n    {sys.executable} -m pip install -r {os.path.join(ROOT, 'requirements.txt')}")
    st.stop()
with open(os.path.join(ROOT, "app", "style.css")) as _f:
    st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)
with open(os.path.join(ROOT, "app", "forest.html")) as _f:      # watercolour meadow: clouds, hills, drifting seeds and sparkles
    st.markdown(_f.read(), unsafe_allow_html=True)


def here(p):
    """Relative paths are tried from the current folder, then from the project folder."""
    return p if os.path.isabs(p) or os.path.exists(p) else os.path.join(ROOT, p)


ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/flox_challenge_a_pixel_to_gps", help="Flox folder")
ap.add_argument("--results", default="results", help="B's boxes_clean.csv, tracks.csv, uncertainty/")
ap.add_argument("--calib", default="calib", help="geometry's lens.json")
ap.add_argument("--roads", default="data/roads.geojson", help="from scripts/fetch_roads.py")
ap.add_argument("--geo", default=None, help="geometry file with pixel_to_latlon (default: geo.py, else the stand-in)")
args, _ = ap.parse_known_args()
DATA, RESULTS, CALIB, ROADS = here(args.data), here(args.results), here(args.calib), here(args.roads)
GEO = [here(args.geo)] if args.geo else [os.path.join(ROOT, "geo.py"), os.path.join(ROOT, "geocam", "pixel_geo.py"),
                                         os.path.join(ROOT, "tests", "stand_in_geo.py")]

if not os.path.exists(os.path.join(DATA, "events.jsonl")):
    st.error(f"Flox data not found in '{DATA}'. Unzip flox_challenge_a_pixel_to_gps into data/ "
             "(it stays out of git), or pass --data <folder>.")
    st.stop()


@st.cache_resource
def load(version):                     # version: bump to re-read the files teammates just pushed
    return FloxApp(ROOT, DATA, RESULTS, CALIB, ROADS, GEO)


@st.cache_data(max_entries=6, show_spinner="Loading the clip…")
def player(version, event_id, page_mtime):
    """The whole player page for one clip (frames included), built once per clip (and when player.html changes)."""
    data = json.dumps(load(version).bundle(event_id, width=1152, quality=72), separators=(",", ":"))
    with open(os.path.join(ROOT, "app", "player.html")) as f:
        return f.read().replace("__DATA__", data.replace("</", "<\\/"))


@st.cache_data(max_entries=2, show_spinner="Loading the track log…")
def deerlife(version, page_mtime):
    """Track log page: every deer track as a record (route, measurements, frame), with rankings."""
    data = json.dumps(load(version).deer_profiles(), separators=(",", ":"))
    with open(os.path.join(ROOT, "app", "deerlife.html")) as f:
        return f.read().replace("__DATA__", data.replace("</", "<\\/"))


@st.cache_data(max_entries=2, show_spinner="Setting up the game…")
def game(version, page_mtime):
    """The guessing game page: globe intro plus a pool of rounds from every camera."""
    data = json.dumps(load(version).game_pool(), separators=(",", ":"))
    with open(os.path.join(ROOT, "app", "game.html")) as f:
        return f.read().replace("__DATA__", data.replace("</", "<\\/"))


ss = st.session_state
ss.setdefault("version", 0)
A = load(ss.version)

# ------------------------------------------------------------------ top bar: camera, clip, reload
@st.cache_data(max_entries=6, show_spinner="Drawing every path…")
def paths_html(version, camera, include_night=False):
    """Accumulated paths + density map of one camera (extras/path_map.py), as HTML."""
    from extras.export_geojson import load_tables
    from extras.path_map import map_html
    events, tracks, _ = load_tables(RESULTS, DATA)
    return map_html(A, tracks, events, camera, include_night)


cams = sorted(A.cameras, key=lambda c: (A.cameras[c]["site"] != "sattra_gard_field", c))   # field camera first
cam_label = {c: f"{A.cameras[c]['site'].replace('sattra_gard_', '').replace('_', ' ').capitalize()} camera · "
                f"{c[-6:]} · facing {A.cameras[c]['camera_heading_deg']}°" for c in cams}
c0, cm, c1, c2, c4, c3 = st.columns([1.2, 2.0, 1.05, 1.1, 0.55, 0.4], vertical_alignment="bottom")
with open(os.path.join(ROOT, "app", "fawn.svg")) as _f:
    FAWN = _f.read()
c0.markdown(f'<div class="brand"><div class="brand-logo">{FAWN}</div><div><div class="brand-name">Where exactly is that deer?</div>'
            '<div class="brand-sub">Flox edge cameras · Sättra Gård</div></div></div>', unsafe_allow_html=True)
mode = cm.segmented_control("Mode", ["Explore", "Guess the deer", "Track log", "Heat map"], default="Explore", key="mode") or "Explore"
DEV = True                                  # always show reload and data sources
if c3.button("↻ Reload", help="Re-read teammates' files: tracks.csv, ellipses, geo.py, lens.json, roads",
             use_container_width=True):
    ss.version += 1; st.cache_data.clear(); st.rerun()
if mode == "Track log":
    LIFE = os.path.join(ROOT, "app", "deerlife.html")
    st.markdown("""<style>   /* Deer life fits the window: no page scroll */
      html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main { overflow: hidden !important; }
      .block-container, [data-testid="stMainBlockContainer"] { padding-bottom: .4rem !important; }
      [data-testid="stElementContainer"]:has(iframe), [data-testid="stIFrame"], iframe[title="st.iframe"] {
        height: calc(100vh - 205px) !important; min-height: 420px; }
      [data-testid="stElementContainer"]:has(iframe) { flex: 0 0 auto !important; }   /* wrapper follows, footer sits below */
    </style>""", unsafe_allow_html=True)
    components.html(deerlife(ss.version, os.path.getmtime(LIFE)), height=780, scrolling=False)
    st.markdown('<div class="foot">Photos and camera positions: Flox · Imagery: Esri World Imagery · Roads: © OpenStreetMap '
                'contributors (ODbL). Every value is measured from the deer\'s track (results/tracks.csv).</div>',
                unsafe_allow_html=True)
    st.stop()
if mode == "Guess the deer":
    GAME = os.path.join(ROOT, "app", "game.html")
    st.markdown("""<style>   /* the game fits the window: no page scroll */
      html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main { overflow: hidden !important; }
      .block-container, [data-testid="stMainBlockContainer"] { padding-bottom: .4rem !important; }
      [data-testid="stIFrame"], iframe[title="st.iframe"] { height: calc(100vh - 175px) !important; min-height: 420px; }
    </style>""", unsafe_allow_html=True)
    components.html(game(ss.version, os.path.getmtime(GAME)), height=820, scrolling=False)
    st.markdown('<div class="foot">Frames and camera positions: Flox · Imagery: Esri World Imagery · '
                'Globe: MapLibre GL. Answers are the model\'s positions, not surveyed ground truth.</div>',
                unsafe_allow_html=True)
    st.stop()
cam = c1.selectbox("Camera", cams, format_func=lambda c: cam_label.get(c, c))
if mode == "Heat map":
    night = c2.toggle("Night clips too", value=False, help="Add the night (infrared) clips to the day clips")
    st.markdown("""<style>   /* the map fits the window */
      [data-testid="stElementContainer"]:has(iframe), [data-testid="stIFrame"], iframe[title="st.iframe"] {
        height: calc(100vh - 290px) !important; min-height: 420px; }
      [data-testid="stElementContainer"]:has(iframe) { flex: 0 0 auto !important; }
    </style>""", unsafe_allow_html=True)
    st.markdown('<div class="trust-head"><span class="trust-eyebrow">Paths &amp; density</span>'
                f'<h2>Where the deer walk · {cam_label.get(cam, cam).split(" · facing")[0]}</h2>'
                f'<p>Every {"" if night else "day "}clip of this camera on one map: each line is a deer track, coloured by clip; '
                'the glow is where foot points pile up (more deer, warmer colour). Layers: top right.</p></div>',
                unsafe_allow_html=True)
    try:
        page = paths_html(ss.version, cam, night)
        c4.download_button("⬇ Map", page, file_name=f"paths_{cam}{'_all' if night else ''}.html", mime="text/html",
                           use_container_width=True, help="Download this map as a standalone HTML file (open in any browser)")
        components.html(page, height=640, scrolling=False)
    except Exception as e:
        st.warning(f"Paths map unavailable: {type(e).__name__}: {e}")
    st.markdown('<div class="foot">Positions: our pipeline (results/tracks.csv) · Imagery: Esri World Imagery · '
                'Map: Leaflet / folium. Same map as extras/path_map.py.</div>', unsafe_allow_html=True)
    st.stop()
clips = A.clips(cam)
if not clips:
    st.warning("No clips for this camera."); st.stop()
by_id = {c["event_id"]: c for c in clips}
clip_label = {e: f"{c['time_local'][5:16].replace('T', ' ')} · {'night' if c['night'] else 'day'} · "
                 f"{c['n_tracks']} deer track{'s' * (c['n_tracks'] != 1)}" for e, c in by_id.items()}
eid = c2.selectbox("Clip", list(by_id), index=max(range(len(clips)), key=lambda k: clips[k]["n_tracks"]),  # busiest first
                   format_func=lambda e: clip_label.get(e, e))

# ------------------------------------------------------------------ the player
n_tracks = len(A.tracks.get(eid, {}))
height = 70 + 112 + 470 + 14 + (104 + max(n_tracks, 1) * 22) + 14 + 108 + 12 + 168   # 112: alert + deterrent banners
PAGE = os.path.join(ROOT, "app", "player.html")
components.html(player(ss.version, eid, os.path.getmtime(PAGE)), height=height, scrolling=False)


# ------------------------------------------------------------------ GeoJSON export (extras/export_geojson.py)
@st.cache_data(max_entries=8, show_spinner="Building GeoJSON…")
def geojson_files(version, event_ids):
    from extras.export_geojson import export_for_app
    return export_for_app(A, list(event_ids), RESULTS, DATA)


@st.cache_data(max_entries=2, show_spinner="Zipping every clip…")
def geojson_zip(version):
    import io, zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for e, text in geojson_files(version, tuple(sorted(A.events))).items():
            z.writestr(f"{e}.geojson", text)
    return buf.getvalue()


with c4.popover("⬇ Export", use_container_width=True, help="Download positions as GeoJSON (WGS84) for GIS or Flox's systems"):
    st.markdown("**GeoJSON (WGS84)**  \nCamera, viewshed, one line per deer track, every box with its 90 % region.")
    try:
        one = geojson_files(ss.version, (eid,)).get(eid)
        if one:
            st.download_button("This clip (.geojson)", one, file_name=f"{eid}.geojson", mime="application/geo+json",
                               use_container_width=True)
        st.download_button("All clips (.zip)", geojson_zip(ss.version), file_name="flox_deer_geojson.zip",
                           mime="application/zip", use_container_width=True)
    except Exception as e:                       # the export must never take the player down
        st.caption(f"Export unavailable: {type(e).__name__}: {e}")
    st.caption("Open them in QGIS or geojson.io." + (" Same files as `extras/export_geojson.py`." if DEV else ""))
    st.markdown("**Paths map (HTML)**  \nEvery day clip of this camera on one aerial map, with a density layer.")
    try:
        st.download_button("All day paths, this camera (.html)", paths_html(ss.version, cam), file_name=f"paths_{cam}.html",
                           mime="text/html", use_container_width=True)
    except Exception as e:
        st.caption(f"Paths map unavailable: {type(e).__name__}: {e}")
    if DEV:
        st.caption("Same map as `extras/path_map.py`; open it in a browser.")

# ------------------------------------------------------------------ accuracy and sources
def accuracy_view(acc, unc, cameras):
    """results/accuracy.json (flat, geometry) + uncertainty/summary.json (per camera, tracks) -> data for accuracy.html."""
    if not acc:
        return None
    unc_band = {"0-10m": "0-10 m", "10-25m": "10-25 m", "25-50m": "25-50 m", "50-100m": "50-inf m"}
    cams = []
    for c in sorted(cameras, key=lambda c: (cameras[c]["site"] != "sattra_gard_field", c)):
        k = c[-3:]
        if f"{k}_height_m" not in acc:
            continue
        bands = {}
        for b in unc_band:
            reg = ((unc or {}).get(c) or {}).get(unc_band[b]) or {}
            bands[b] = dict(map=acc.get(f"{k}_map_err90_{b}_m"), range=acc.get(f"{k}_range_err90_{b}_m"),
                            range_pct=acc.get(f"{k}_range_err90_{b}_pct"),
                            region=(f"{2 * reg['median_along_ray_half_m']:.0f} m deep × {2 * reg['median_across_half_m']:.0f} m wide"
                                    if "median_along_ray_half_m" in reg else None))
        site = cameras[c]["site"].replace("sattra_gard_", "").replace("_", " ").capitalize()
        cams.append(dict(name=f"{site} camera · {c[-6:]}", height=acc.get(f"{k}_height_m"), tilt=round(acc.get(f"{k}_tilt_deg") or 0),
                         boxes=acc.get(f"{k}_deer_boxes"), median=acc.get(f"{k}_deer_dist_median_m"), bands=bands))
    lens = None
    if acc.get("lens_f_px"):
        lens = dict(fov=round(acc.get("lens_fov_width_deg") or 0), lines=acc.get("lens_n_lines"),
                    f_pct=round(100 * (acc.get("lens_f_std_px") or 0) / acc["lens_f_px"], 1))
    return dict(cams=cams, lens=lens)


@st.cache_data(max_entries=2)
def accuracy_page(version, page_mtime):
    view = accuracy_view(A.accuracy, A.unc_summary, A.cameras)
    if not view:
        return None
    with open(os.path.join(ROOT, "app", "accuracy.html")) as f:
        return f.read().replace("__DATA__", json.dumps(view, separators=(",", ":")).replace("</", "<\\/")), len(view["cams"])


with st.container(key="trust"):
    st.markdown('<div class="trust-head"><span class="trust-eyebrow">Accuracy</span>'
                '<h2>How much to trust the dots</h2>'
                '<p>How far a dot on the map can be from where the deer really stood, per camera and distance.</p></div>',
                unsafe_allow_html=True)
    ACC = os.path.join(ROOT, "app", "accuracy.html")
    page = accuracy_page(ss.version, os.path.getmtime(ACC))
    if page:
        components.html(page[0], height=170 + 220 * ((page[1] + 2) // 3), scrolling=False)
    else:
        st.caption("Accuracy numbers appear here once the camera calibration has been run."
                   + (" (Needs results/accuracy.json: scripts/pipeline.py --stage accuracy.)" if DEV else ""))
    with st.expander("Data sources"):
        if A.clean_summary:
            cs = [r for r in A.clean_summary if r["camera"] == cam]
            st.caption(f"Box cleaning for this camera: {sum(r['kept'] for r in cs)} of {sum(r['boxes'] for r in cs)} edge-model "
                       "boxes kept (dropped: score under 0.5, outside the image circle, night glare).")
        if DEV:
            st.caption(f"Geometry: {os.path.relpath(A.geo_path, ROOT) if A.geo_path else 'none yet'} · Boxes: {A.boxes_source} · "
                       f"Tracks: {A.tracks_source or 'none yet'}")
st.markdown('<div class="foot">Clips, camera positions and boxes: Flox · Aerial imagery: Esri World Imagery · '
            'Roads and streets: © OpenStreetMap contributors (ODbL)</div>', unsafe_allow_html=True)
