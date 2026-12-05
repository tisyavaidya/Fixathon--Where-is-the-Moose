"""BACKUP app for the Amsterdam dunes data (team plan: only if the Flox fisheye model fails). Main app: app/app.py.

    pip install streamlit streamlit-folium folium pyproj opencv-python
    streamlit run app/app_dunes.py -- --results results
    (or simply: python app/app_dunes.py --results results - it relaunches itself with streamlit run)

Left: trail-camera photo with box + foot point. Right: aerial map with camera pin,
view cone, animal dots and burst track. Below: numbers and the accuracy panel.
Reads the folders written by scripts/dunes_measure.py (one per camera).
"""
import argparse, os, sys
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

st.set_page_config(page_title="Where exactly is that moose?", layout="wide")
try:
    import folium
    from streamlit_folium import st_folium
    from geocam.appdata import CameraResult
except ModuleNotFoundError as e:
    st.error(f"Missing Python package '{e.name}'. Install the requirements with the same Python "
             f"that runs Streamlit:\n\n    {sys.executable} -m pip install -r {os.path.join(ROOT, 'requirements.txt')}")
    st.stop()

ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results")
args, _ = ap.parse_known_args()
results = args.results
if not os.path.isabs(results) and not os.path.isdir(results):      # started from another folder:
    results = os.path.join(ROOT, results)                            # look next to the project instead

st.title("Where exactly is that animal?")
st.caption("One fixed trail camera + a free aerial photo → map position, distance, size and heading.")

cams = sorted(d for d in os.listdir(results) if os.path.exists(os.path.join(results, d, "camera.json"))) \
    if os.path.isdir(results) else []
if not cams:
    st.error(f"No camera results in '{results}'. Each camera needs a folder there written by "
             "scripts/dunes_measure.py (camera.json, summary.json, calib_fitted.json, animals.csv). "
             "Run the pipeline first, or pass another folder: streamlit run app/app.py -- --results <folder>")
    st.stop()


@st.cache_resource
def load(folder):
    return CameraResult(folder)


@st.cache_data(max_entries=32)
def annotated(folder, image_id):
    return load(folder).annotated_image(image_id)


cam_name = st.sidebar.selectbox("Camera", cams)
folder = os.path.join(results, cam_name)
R = load(folder)
only_reliable = st.sidebar.checkbox("Only reliable positions (σ < 2 m)", True)
reach = st.sidebar.slider("View cone length (m)", 5, 60, 20)
basemap = st.sidebar.radio("Aerial photo", ["PDOK Luchtfoto (NL)", "Esri World Imagery"])

images = [i for i in R.images if not only_reliable or any(r["reliable"] == "True" for r in R.rows_for(i))]
if not images:
    st.warning("No animal images for this camera."); st.stop()
if "idx" not in st.session_state or st.session_state.get("cam") != cam_name:
    st.session_state.idx, st.session_state.cam = 0, cam_name
st.session_state.idx = min(st.session_state.idx, len(images) - 1)   # list shrinks when "only reliable" is ticked
c1, c2, c3 = st.sidebar.columns(3)
if c1.button("◀"): st.session_state.idx = max(0, st.session_state.idx - 1)
if c3.button("▶"): st.session_state.idx = min(len(images) - 1, st.session_state.idx + 1)
st.session_state.idx = st.sidebar.slider("Image", 0, len(images) - 1, st.session_state.idx)
img_id = images[st.session_state.idx]
rows = R.rows_for(img_id)
main = max(rows, key=lambda r: (float(r["x2"]) - float(r["x1"])) * (float(r["y2"]) - float(r["y1"])))

left, right = st.columns([1.15, 1])
with left:
    photo = annotated(folder, img_id)
    if photo is None:
        st.warning(f"Photo for {img_id} not found in the package.")
    else:
        st.image(photo, caption=f"{img_id} · {main['timestamp']} · {main['species']}", use_container_width=True)
with right:
    lat0, lon0 = R.camera_latlon
    m = folium.Map(location=[lat0, lon0], zoom_start=20, max_zoom=22, tiles=None)
    if basemap.startswith("PDOK"):
        folium.WmsTileLayer("https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0", layers="Actueel_orthoHR",
                            fmt="image/jpeg", name="PDOK", attr="Luchtfoto © Beeldmateriaal Nederland / PDOK (CC BY 4.0)",
                            max_zoom=22).add_to(m)
    else:
        folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                         attr="Esri World Imagery", max_zoom=22, max_native_zoom=19).add_to(m)
    cone = R.view_cone(reach)
    if len(cone) >= 3:
        folium.Polygon(cone, color="#ffd34d", weight=1, fill=True, fill_opacity=0.15).add_to(m)
    folium.Marker([lat0, lon0], tooltip="camera (fitted)", icon=folium.Icon(color="blue", icon="camera")).add_to(m)
    if (R.cam["lat"], R.cam["lon"]) != (lat0, lon0):
        folium.CircleMarker([R.cam["lat"], R.cam["lon"]], radius=4, color="white",
                            tooltip="camera (deployment record)").add_to(m)
    for r in R.animals:                                        # all animals, faint
        if only_reliable and r["reliable"] != "True":
            continue
        folium.CircleMarker([float(r["lat"]), float(r["lon"])], radius=2, color="#bbbbbb", fill=True).add_to(m)
    burst = [r for r in R.burst_rows(main["burst_id"]) if r["reliable"] == "True"] if main["burst_id"] else []
    if len(burst) > 1:
        folium.PolyLine([[float(r["lat"]), float(r["lon"])] for r in burst], color="#ff8c1a", weight=3).add_to(m)
    for r in rows:
        folium.Circle([float(r["lat"]), float(r["lon"])], radius=max(float(r["sigma_m"]), 0.1),
                      color="red", fill=True, fill_opacity=0.25, tooltip=f"±{r['sigma_m']} m (1σ)").add_to(m)
        folium.CircleMarker([float(r["lat"]), float(r["lon"])], radius=5, color="red", fill=True).add_to(m)
    st_folium(m, height=520, use_container_width=True, returned_objects=[])

k = st.columns(5)
k[0].metric("Species", main["species"].split()[-1] if main["species"] else "?")
k[1].metric("Distance", f"{float(main['dist_m']):.1f} m", f"±{main['sigma_m']} m", delta_color="off")
k[2].metric("Height", f"{float(main['height_m']):.2f} m", main["size_check"] or None, delta_color="off")
k[3].metric("Heading", f"{main['heading_deg']}°" if main["heading_deg"] else "–")
k[4].metric("Speed", f"{main['speed_mps']} m/s" if main["speed_mps"] else "–")
st.caption(f"Position {float(main['east_m']):+.1f} m east, {float(main['north_m']):+.1f} m north of the camera "
           f"({main['lat']}, {main['lon']}). Flat-ground assumption; camera {R.cam['height']} m above ground.")

with st.expander("Accuracy (how much to trust the dot)", expanded=True):
    s = R.summary
    if R.paired and R.paired.get("n_pairs"):
        st.metric("Same animal, two cameras: gap between the dots", f"{R.paired['median_gap_m']:.2f} m",
                  f"{R.paired['n_pairs']} paired sightings", delta_color="off")
        st.write("By distance band (median m, n):", R.paired["gap_by_band_median_n"])
    a1, a2, a3 = st.columns(3)
    loo = s["loo_median_m"].get(s["model"])
    a1.metric("Leave-one-out landmark error", f"{loo:.2f} m" if loo is not None else "–",
              f"model: {s['model']}, {s['n_landmarks']} landmarks", delta_color="off")
    if s.get("two_landmark_median_m") is not None:
        a2.metric("With only 2 landmarks", f"{s['two_landmark_median_m']:.2f} m", "known camera height", delta_color="off")
    if s.get("pnp_camera_vs_deployment_record"):
        p = s["pnp_camera_vs_deployment_record"]
        a3.metric("Camera found vs GPS record", f"{p['offset_m']} m", f"est. height {p['est_height_m']} m", delta_color="off")
    st.write("Leave-one-out by distance band (median m, n):", s.get("loo_by_band_median_n", {}).get(s["model"], {}))
    st.dataframe(R.accuracy_table(), use_container_width=True, hide_index=True)
    st.caption("Errors are measured on clicked landmarks held out of the calibration, not on animals "
               "(no animal ground truth exists in this dataset). They grow quickly with distance for a camera this low.")
st.caption("Data: Amsterdam Water Supply Dunes camera-trap pilots (Evans, Zilber & Kissling 2024, CC BY 4.0) · "
           "Aerial: PDOK Luchtfoto (CC BY 4.0) · Detector: MegaDetector")
