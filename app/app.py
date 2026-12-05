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

THEME = ["--theme.base=dark", "--theme.primaryColor=#ffb547", "--theme.backgroundColor=#0b1210",   # also in .streamlit/config.toml
         "--theme.secondaryBackgroundColor=#14201c", "--theme.textColor=#e8efe9"]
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


@st.cache_data(max_entries=2, show_spinner="Waking up the deer…")
def deerlife(version, page_mtime):
    """Deer life page: dating profiles, Strava activities and a tabloid front page, built from every track."""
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
cams = sorted(A.cameras, key=lambda c: (A.cameras[c]["site"] != "sattra_gard_field", c))   # field camera first
cam_label = {c: f"{A.cameras[c]['site'].replace('sattra_gard_', '').replace('_', ' ').capitalize()} camera · "
                f"{c[-6:]} · facing {A.cameras[c]['camera_heading_deg']}°" for c in cams}
c0, cm, c1, c2, c3 = st.columns([0.95, 1.45, 1.15, 1.35, 0.45], vertical_alignment="bottom")
c0.markdown('<div class="brand"><div class="brand-logo">🦌</div><div><div class="brand-name">Deer locator</div>'
            '<div class="brand-sub">Flox · Sättra Gård</div></div></div>', unsafe_allow_html=True)
mode = cm.segmented_control("Mode", ["Explore", "Guess the deer", "Deer life"], default="Explore", key="mode") or "Explore"
if c3.button("↻ Reload", help="Re-read teammates' files: tracks.csv, ellipses, geo.py, lens.json, roads",
             use_container_width=True):
    ss.version += 1; st.cache_data.clear(); st.rerun()
if mode == "Deer life":
    LIFE = os.path.join(ROOT, "app", "deerlife.html")
    components.html(deerlife(ss.version, os.path.getmtime(LIFE)), height=780, scrolling=False)
    st.markdown('<div class="foot">Photos and camera positions: Flox · Imagery: Esri World Imagery · Roads: © OpenStreetMap '
                'contributors (ODbL). Every number is from the deer\'s real track; the personalities are made up.</div>',
                unsafe_allow_html=True)
    st.stop()
if mode == "Guess the deer":
    GAME = os.path.join(ROOT, "app", "game.html")
    components.html(game(ss.version, os.path.getmtime(GAME)), height=820, scrolling=False)
    st.markdown('<div class="foot">Frames and camera positions: Flox · Imagery: Esri World Imagery · '
                'Globe: MapLibre GL. Answers are the model\'s positions, not surveyed ground truth.</div>',
                unsafe_allow_html=True)
    st.stop()
cam = c1.selectbox("Camera", cams, format_func=lambda c: cam_label.get(c, c))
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

# ------------------------------------------------------------------ accuracy and sources
with st.expander("Accuracy: how much to trust the dots"):
    a1, a2 = st.columns(2)
    with a1:
        st.markdown("**Camera geometry**")
        if A.accuracy:
            st.json(A.accuracy)
        else:
            st.caption("Waiting for results/accuracy.json from the geometry track: leave-one-out landmark error by "
                       "distance band, two forest cameras on the same trees, landmark fit vs. deer-as-ruler fit.")
    with a2:
        st.markdown("**Uncertainty regions (90 %)**")
        if A.unc_summary:
            st.dataframe([dict(band=b, **v) for b, v in A.unc_summary.items() if isinstance(v, dict) and "n" in v],
                         use_container_width=True, hide_index=True)
            st.caption(f"settings: {A.unc_summary.get('settings')}")
        else:
            st.caption("Waiting for results/uncertainty/ from the tracks track (scripts/uncertainty.py).")
    if A.clean_summary:
        cs = [r for r in A.clean_summary if r["camera"] == cam]
        st.caption(f"Box cleaning for this camera: {sum(r['kept'] for r in cs)} of {sum(r['boxes'] for r in cs)} edge-model "
                   "boxes kept (dropped: score under 0.5, outside the image circle, night glare).")
    st.caption(f"Geometry: {os.path.relpath(A.geo_path, ROOT) if A.geo_path else 'none yet'} · Boxes: {A.boxes_source} · "
               f"Tracks: {A.tracks_source or 'none yet'}")
st.markdown('<div class="foot">Clips, camera positions and boxes: Flox · Aerial imagery: Esri World Imagery · '
            'Roads and streets: © OpenStreetMap contributors (ODbL)</div>', unsafe_allow_html=True)
