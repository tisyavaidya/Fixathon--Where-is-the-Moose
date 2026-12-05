"""End-to-end test: run scripts/pipeline.py on the real Flox clips into a temporary folder and
check every handoff between the stages (geometry -> B's tracks -> uncertainty -> accuracy).

    uv run pytest tests/test_pipeline.py -v          (~30 s; skipped without the Flox data)

It never writes to the committed calib/ or results/.
"""
import csv
import importlib.util
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "flox_challenge_a_pixel_to_gps")
CAMERAS = ("EDGE-001-000068", "EDGE-001-000013", "EDGE-001-000067")

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "events.jsonl")),
                                reason="Flox data not in data/flox_challenge_a_pixel_to_gps")


def run_pipeline(calib, results, *extra):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "pipeline.py"),
                           "--calib", str(calib), "--results", str(results), "--n_samples", "40", *extra],
                          cwd=ROOT, capture_output=True, text=True)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    base = tmp_path_factory.mktemp("pipeline")
    calib, results = base / "calib", base / "results"
    p = run_pipeline(calib, results)
    assert p.returncode == 0, p.stdout + p.stderr
    return dict(calib=str(calib), results=str(results), stdout=p.stdout)


@pytest.fixture(scope="module")
def geo(run):
    """geo.py loaded by path (as B's scripts and C's app do), reading the run's calib dir."""
    os.environ["GEO_CALIB_DIR"] = run["calib"]
    spec = importlib.util.spec_from_file_location("geo_under_test", os.path.join(ROOT, "geo.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    yield m
    os.environ.pop("GEO_CALIB_DIR", None)


def rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------- the run itself
def test_every_stage_ran(run):
    log = json.load(open(os.path.join(run["results"], "pipeline_run.json")))
    assert log["ok"]
    assert [s["stage"] for s in log["stages"]] == ["frames", "lines", "lens", "pose", "ruler",
                                                    "boxes", "tracks", "uncertainty", "accuracy"]


# ----------------------------------------------------------------------------- geometry outputs
def test_lens_contract(run):
    lens = json.load(open(os.path.join(run["calib"], "lens.json")))
    for k in ("f", "k1", "cx", "cy", "R"):           # what C's app and B's uncertainty read
        assert isinstance(lens[k], (int, float))
    assert 780 < lens["f"] < 870                      # plumb-line fit: 110 deg across the visible circle
    assert (lens["cx"], lens["cy"]) == (960.0, 540.0)


def test_cameras_calibrated_and_reproducible(run):
    for c in CAMERAS:
        new = json.load(open(os.path.join(run["calib"], f"{c}.json")))
        assert new["meta"]["fitted"] and "deer" in new["meta"]["method"]
        p = new["pose"]
        assert 0.3 <= p["height_m"] <= 3.0 and -15 <= p["tilt_deg"] <= 60
        committed = json.load(open(os.path.join(ROOT, "calib", f"{c}.json")))["pose"]
        for k in ("height_m", "tilt_deg", "roll_deg", "heading_deg"):
            assert abs(p[k] - committed[k]) < 0.05, (c, k, p[k], committed[k])
    field = json.load(open(os.path.join(run["calib"], "EDGE-001-000068.json")))["pose"]
    assert 1.8 <= field["height_m"] <= 2.4            # inside Flox's recommended 6-8 ft


def test_geo_interface(geo, run):
    cam = "EDGE-001-000068"
    assert geo.is_fitted(cam)
    assert all(math.isnan(x) for x in geo.pixel_to_latlon(cam, 960, 100))        # sky
    assert all(math.isnan(x) for x in geo.pixel_to_latlon(cam, 20, 540))         # dark housing
    lat, lon = geo.pixel_to_latlon(cam, 960, 700)
    clat, clon = geo.camera_latlon(cam)
    assert 0 < geo.distance_m(cam, 960, 700) < 10
    assert lon > clon                                                            # camera looks east
    u, v = geo.latlon_to_pixel(cam, lat, lon)
    assert abs(u - 960) < 0.5 and abs(v - 700) < 0.5                             # round trip
    U = np.array([600.0, 960.0, 1300.0])
    V = np.array([800.0, 600.0, 500.0])
    assert np.asarray(geo.pixel_to_latlon(cam, U, V)[0]).shape == (3,)           # arrays work


# ----------------------------------------------------------------------------- B's stages on top of geo.py
def test_boxes_contract(run):
    kept = rows(os.path.join(run["results"], "boxes_clean.csv"))
    assert len(kept) > 400
    assert {r["camera"] for r in kept} == set(CAMERAS)


def test_tracks_contract(run, geo):
    tr = rows(os.path.join(run["results"], "tracks.csv"))
    assert len(tr) > 300
    need = {"event_id", "camera", "track_id", "frame_index", "t_s", "foot_u", "foot_v", "h_px",
            "lat", "lon", "east_m", "north_m", "dist_m", "speed_mps", "heading_deg"}
    assert need <= set(tr[0])
    events = {json.loads(l)["event_id"] for l in open(os.path.join(DATA, "events.jsonl")) if l.strip()}
    for r in tr:
        assert r["event_id"] in events
        assert float(r["t_s"]) == int(r["frame_index"]) / 2                     # time contract
        assert 0 <= float(r["foot_u"]) <= 1920 and 0 <= float(r["foot_v"]) <= 1080
    mapped = [r for r in tr if r["lat"] not in ("", "nan")]
    assert len(mapped) / len(tr) > 0.9
    # the tracks were mapped with the SAME geometry the run produced
    for r in mapped[::25]:
        d = geo.distance_m(r["camera"], float(r["foot_u"]), float(r["foot_v"]))
        assert abs(d - float(r["dist_m"])) < 0.05 * max(d, 1), (r, d)


def test_tracks_are_plausible(run):
    tr = rows(os.path.join(run["results"], "tracks.csv"))
    speeds = [float(r["speed_mps"]) for r in tr if r["speed_mps"] not in ("", "nan")]
    assert np.median(speeds) < 2.5                    # deer walk/graze, ~0.5-2 m/s
    field = [float(r["dist_m"]) for r in tr if r["camera"] == "EDGE-001-000068" and r["dist_m"] not in ("", "nan")]
    assert 15 < np.median(field) < 70                 # the field deer are tens of metres out


def test_uncertainty_contract(run):
    u = os.path.join(run["results"], "uncertainty")
    gj = json.load(open(os.path.join(u, "ellipses.geojson")))
    assert len(gj["features"]) > 100
    ring = gj["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1]                        # closed polygon, lon/lat order
    assert 17 < ring[0][0] < 18 and 59 < ring[0][1] < 60
    summ = json.load(open(os.path.join(u, "summary.json")))
    assert set(summ) == set(CAMERAS)
    assert summ["EDGE-001-000068"]["sigmas"]["tilt"] < 1.0       # fitted pose sigma, not the 2 deg default
    # error grows with distance: compare the nearest and farthest band that hold deer
    for c, sm in summ.items():
        bands = [b for b in ("0-10 m", "10-25 m", "25-50 m", "50-inf m") if isinstance(sm.get(b), dict)]
        if len(bands) >= 2:
            assert sm[bands[0]]["median_along_ray_half_m"] < sm[bands[-1]]["median_along_ray_half_m"], (c, sm)


def test_accuracy_contract(run):
    acc = json.load(open(os.path.join(run["results"], "accuracy.json")))
    for k in ("lens_f_px", "068_height_m", "068_tilt_deg", "068_range_err90_0-10m_m", "068_map_err90_10-25m_m", "note"):
        assert k in acc
    assert all(not isinstance(v, (dict, list)) for v in acc.values())        # flat, as the app expects
    assert acc["068_range_err90_0-10m_m"] < acc["068_range_err90_25-50m_m"]


# ----------------------------------------------------------------------------- broken handoffs fail loudly
def test_missing_handoff_stops_the_run(tmp_path):
    # tracks without cleaned boxes: the pipeline must stop and say where
    p = run_pipeline(tmp_path / "calib", tmp_path / "results", "--stages", "tracks")
    assert p.returncode != 0
    assert "tracks" in p.stdout and "FAILED" in p.stdout
    log = json.load(open(tmp_path / "results" / "pipeline_run.json"))
    assert not log["ok"]


def test_missing_data_is_reported(tmp_path):
    p = run_pipeline(tmp_path / "calib", tmp_path / "results", "--data", str(tmp_path / "nowhere"))
    assert p.returncode != 0
    assert "Flox data not found" in (p.stdout + p.stderr)
