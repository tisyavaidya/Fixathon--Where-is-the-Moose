"""Where exactly is that deer? Streamlit app for Flox's edge cameras at Sättra Gård (team plan, track C).

    pip install -r requirements.txt
    python app/app.py                 # relaunches itself with `streamlit run`
    streamlit run app/app.py -- --data data/flox_challenge_a_pixel_to_gps --results results

Left: the clip frame with the edge-model boxes and foot points, a frame slider over the 60 frames (2 fps).
Right: aerial map with camera pin, viewshed shaded by reliable range, deer tracks with their 90 % regions,
roads from OpenStreetMap and a road alert. Below: distance, speed and heading per deer, then accuracy.
Inputs and who makes them: see geocam/floxapp.py.
"""
import argparse, math, os, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import streamlit as st
from streamlit import runtime

if __name__ == "__main__" and not runtime.exists():
    # Started as `python app/app.py` (e.g. the editor's Run button): there is no Streamlit server then,
    # so widgets return None and st.stop() does nothing. Relaunch properly: streamlit run app.py -- <args>
    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", os.path.abspath(__file__), "--", *sys.argv[1:]]
    sys.exit(stcli.main())

st.set_page_config(page_title="Where exactly is that deer?", layout="wide")
try:
    import folium
    from streamlit_folium import st_folium
    from geocam.floxapp import FloxApp, band, short, MAX_GAP_FRAMES, ALERT_M, FPS
except ModuleNotFoundError as e:
    st.error(f"Missing Python package '{e.name}'. Install the requirements with the same Python "
             f"that runs Streamlit:\n\n    {sys.executable} -m pip install -r {os.path.join(ROOT, 'requirements.txt')}")
    st.stop()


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


@st.cache_data(max_entries=120)
def frame_png(version, event_id, i):
    return load(version).annotated_frame(event_id, i)


@st.cache_data
def viewshed(version, camera):
    return load(version).viewshed(camera)


ss = st.session_state
ss.setdefault("version", 0)
A = load(ss.version)

# ------------------------------------------------------------------ sidebar
st.sidebar.title("Where exactly is that deer?")
cams = sorted(A.cameras, key=lambda c: (A.cameras[c]["site"] != "sattra_gard_field", c))   # field camera first
cam_label = {c: f"{c[-6:]} · {A.cameras[c]['site'].replace('sattra_gard_', '').replace('_', ' ')} · "
                f"{A.cameras[c]['camera_heading_deg']}°" for c in cams}
cam = st.sidebar.selectbox("Camera", cams, format_func=lambda c: cam_label.get(c, c))
clips = A.clips(cam)
if not clips:
    st.warning("No clips for this camera."); st.stop()
by_id = {c["event_id"]: c for c in clips}
clip_label = {e: f"{c['time_local'][5:16].replace('T', ' ')} · {'night' if c['night'] else 'day'} · "
                 f"{c['n_tracks']} deer track{'s' * (c['n_tracks'] != 1)}" for e, c in by_id.items()}
eid = st.sidebar.selectbox("Clip", list(by_id), index=max(range(len(clips)), key=lambda k: clips[k]["n_tracks"]),  # busiest first
                           format_func=lambda e: clip_label.get(e, e))
clip, n = by_id[eid], A.n_frames(eid)
if ss.get("clip") != eid:
    ss.clip, ss.frame = eid, 0
if ss.pop("advance", False):
    ss.frame = (ss.frame + 1) % n
ss.frame = min(ss.get("frame", 0), n - 1)


def step(d):
    ss.frame = min(max(ss.frame + d, 0), n - 1)


b1, b2, b3 = st.sidebar.columns([1, 1, 2])
b1.button("◀", on_click=step, args=(-1,), use_container_width=True)
b2.button("▶", on_click=step, args=(1,), use_container_width=True)
playing = b3.toggle("Play", help="2 frames per second, like the clip")
i = st.sidebar.slider("Frame", 0, n - 1, key="frame", help="time in the clip = frame / 2 s")
st.sidebar.markdown("**Map layers**")
show_view = st.sidebar.checkbox("Viewshed (what the camera watches)", True)
show_unc = st.sidebar.checkbox("90 % uncertainty regions", True)
show_roads = st.sidebar.checkbox("Roads + road alert", True)
show_all = st.sidebar.checkbox("Whole track (not just up to now)", False)
basemap = st.sidebar.radio("Aerial photo", ["Esri World Imagery", "OpenStreetMap"], horizontal=True)
if st.sidebar.button("Reload teammates' files", help="re-read tracks.csv, ellipses, geo.py, lens.json, roads"):
    ss.version += 1; st.rerun()

# ------------------------------------------------------------------ banners
st.title("Where exactly is that deer?")
st.caption("Flox edge camera at Sättra Gård · every box becomes a point on the map, with an honest error")
if A.geo is None:
    st.warning("No camera geometry yet: frames and boxes only. The map fills in when the geometry track's geo.py "
               "(pixel_to_latlon) is in the project folder." + (f" ({A.geo_error})" if A.geo_error else ""))
elif A.stand_in:
    st.warning("**STAND-IN geometry** (tests/stand_in_geo.py: guessed height and tilt). Map positions and distances "
               "are NOT results; never show them in the video. They switch to the real ones when geo.py is in the project folder.")
if A.tracks_source is None:
    st.info("No results/tracks.csv from the tracks track yet: boxes are shown without tracks.")

deer = A.deer_at(eid, i)
road = {d["track_id"]: A.road_status(cam, d["row"]) for d in deer} if show_roads else {}
for d in deer:
    rs = road.get(d["track_id"])
    if rs and rs["alert"]:
        st.error(f"🦌 **Road alert:** deer {short(d['track_id'])} is **{rs['dist_m']:.0f} m from {rs['road']}**, "
                 f"approaching at **{rs['closing_mps']:.1f} m/s**.")

# ------------------------------------------------------------------ frame + map
left, right = st.columns([1.1, 1])
with left:
    st.image(frame_png(ss.version, eid, i), use_container_width=True,
             caption=f"frame {i} / {n - 1} · t = {i / FPS:.1f} s · {clip['time_local'][:19].replace('T', ' ')} local · "
                     f"boxes: {A.boxes_source.split(':')[0]}")
with right:
    c = A.cam_pos[cam]
    m = folium.Map(location=[c["lat"], c["lon"]], zoom_start=19, max_zoom=21, tiles=None, control_scale=True)
    if basemap.startswith("Esri"):
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri World Imagery", max_zoom=21, max_native_zoom=19).add_to(m)
    else:
        folium.TileLayer("OpenStreetMap", max_zoom=21, max_native_zoom=19).add_to(m)
    bounds = [(c["lat"], c["lon"])]
    if show_view:
        vs = viewshed(ss.version, cam)
        for r, op in sorted(zip(vs, (0.30, 0.18, 0.10)), key=lambda t: -t[0]):        # far (light) under near (dark)
            folium.Polygon(vs[r], color="#ffd34d", weight=1, fill=True, fill_opacity=op,
                           tooltip=f"watched ground within {r} m").add_to(m)
        if vs:
            bounds += vs[max(vs)]
    if show_roads and A.roads:
        for ln in A.roads["lines"]:
            folium.PolyLine(ln["latlon"], color="#e6e6e6", weight=3, opacity=0.8, tooltip=ln["name"]).add_to(m)
    rec = A.cameras[cam]
    folium.Marker([c["lat"], c["lon"]], icon=folium.Icon(color="blue", icon="camera"),
                  tooltip=f"camera {cam} ({'fitted position' if c['fitted'] else 'recorded position'}), heading {rec['camera_heading_deg']}°").add_to(m)
    if c["fitted"]:
        folium.CircleMarker([rec["camera_lat"], rec["camera_lon"]], radius=4, color="white", tooltip="recorded position").add_to(m)
    for d in deer:
        r = d["row"]
        if not math.isfinite(r["lat"]):
            continue
        rows = A.tracks[eid][d["track_id"]] if show_all else d["path"]
        pts = [(q["lat"], q["lon"]) for q in rows if math.isfinite(q["lat"])]
        if len(pts) > 1:
            folium.PolyLine(pts, color=d["color"], weight=3, opacity=0.9).add_to(m)
        if show_unc and d["region"]:
            ring = [(la, lo) for lo, la in d["region"]["geometry"]["coordinates"][0]]
            folium.Polygon(ring, color=d["color"], weight=1, fill=True, fill_opacity=0.2,
                           tooltip=f"90 % region: {d['region']['properties'].get('dist_lo_m')}–"
                                   f"{d['region']['properties'].get('dist_hi_m')} m from the camera").add_to(m)
        rs = road.get(d["track_id"])
        if rs and rs["alert"]:
            folium.PolyLine([(r["lat"], r["lon"]), rs["road_latlon"]], color="red", weight=3, dash_array="6").add_to(m)
        folium.CircleMarker([r["lat"], r["lon"]], radius=7 if d["seen_now"] else 5, color="white", weight=2,
                            fill=True, fill_color=d["color"], fill_opacity=1 if d["seen_now"] else 0.5,
                            tooltip=f"deer {short(d['track_id'])}: {r['dist_m']:.1f} m").add_to(m)
        if r["dist_m"] < 300:
            bounds.append((r["lat"], r["lon"]))
    if len(bounds) > 1:
        m.fit_bounds(bounds, max_zoom=20, padding=(20, 20))
    st_folium(m, height=560, use_container_width=True, returned_objects=[], key="map")

# ------------------------------------------------------------------ per deer
COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def fmt(v, nd=1, unit=""):
    return f"{v:.{nd}f}{unit}" if v is not None and isinstance(v, (int, float)) and math.isfinite(v) else "–"


k = st.columns(4)
k[0].metric("Deer on screen", len([d for d in deer if d["seen_now"]]), f"{len(deer)} tracked", delta_color="off")
near = next((d for d in deer if math.isfinite(d["row"]["dist_m"])), None)
k[1].metric("Nearest deer", fmt(near["row"]["dist_m"], 1, " m") if near else "–", band(near["row"]["dist_m"]) if near else None,
            delta_color="off")
moving = [d for d in deer if math.isfinite(d["row"]["speed_mps"])]
fast = max(moving, key=lambda d: d["row"]["speed_mps"]) if moving else None
k[2].metric("Fastest deer", fmt(fast["row"]["speed_mps"], 1, " m/s") if fast else "–",
            f"heading {COMPASS[round(fast['row']['heading_deg'] / 45) % 8]}" if fast and math.isfinite(fast["row"]["heading_deg"]) else None,
            delta_color="off")
alerts = [t for t, rs in road.items() if rs and rs["alert"]]
k[3].metric("Road alerts", len(alerts) if A.roads else "–", f"within {ALERT_M:.0f} m and approaching" if A.roads else "no road file",
            delta_color="off")

table = []
for d in deer:
    r, rs, reg = d["row"], road.get(d["track_id"]), (d["region"] or {}).get("properties", {})
    table.append({"deer": short(d["track_id"]),
                  "seen": "now" if d["seen_now"] else f"{(i - r['frame_index']) / FPS:.1f} s ago",
                  "distance (m)": fmt(r["dist_m"]), "band": band(r["dist_m"]),
                  "90 % range (m)": f"{reg['dist_lo_m']}–{reg['dist_hi_m']}" if reg.get("dist_lo_m") is not None else "–",
                  "speed (m/s)": fmt(r["speed_mps"], 2),
                  "heading": f"{r['heading_deg']:.0f}° {COMPASS[round(r['heading_deg'] / 45) % 8]}" if math.isfinite(r["heading_deg"]) else "–",
                  "road (m)": fmt(rs["dist_m"], 0) if rs else "–",
                  "towards road (m/s)": fmt(rs["closing_mps"], 2) if rs else "–",
                  "standing still": "yes" if str(r.get("static")) == "True" else "",
                  "score": fmt(r["score"], 2)})
if table:
    st.dataframe(table, use_container_width=True, hide_index=True)
else:
    st.caption(f"No deer tracked at this frame (a track stays listed up to {MAX_GAP_FRAMES / FPS:.0f} s after its last box).")

# ------------------------------------------------------------------ accuracy
with st.expander("Accuracy: how much to trust the dots", expanded=False):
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
st.caption("Clips, camera positions and boxes: Flox · Aerial: Esri World Imagery · Roads: © OpenStreetMap contributors (ODbL)")

if playing:                                    # next frame after 0.5 s, like the 2 fps clip
    time.sleep(0.5)
    ss.advance = True
    st.rerun()
